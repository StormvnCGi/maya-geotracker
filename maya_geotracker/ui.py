"""PySide6 / PySide2 Tabbed UI Window for Maya GeoTracker v0.9 (Maya 2022 - 2026)."""

import os
import threading
import webbrowser
from typing import List, Optional

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    from shiboken6 import wrapInstance, isValid as _qt_is_valid
except ImportError:
    from PySide2 import QtCore, QtGui, QtWidgets
    from shiboken2 import wrapInstance, isValid as _qt_is_valid

import maya.cmds as cmds
import maya.OpenMayaUI as omui
import maya.api.OpenMayaUI as omui2

import maya_geotracker.state as state_mod
from maya_geotracker import (
    camera_utils,
    pnp_solver,
    display_utils,
    tracker,
    rigid_tracker,
    mesh_presets,
    texture_builder,
    face_align,
    exporter,
    mask_painter,
    face_tracker,
    face_reshape,
    mesh_warp,
    corrective_sculpt,
    icons,
    updater,
)


AXIS_NAMES = state_mod.AXIS_NAMES
_WINDOW_INSTANCE: Optional["GeoTrackerWindow"] = None
_CTX_INSTANCE_NAME = "geoTrackerPinContext1"

TRACK_ENGINE_OPTIONS = [
    ("Hybrid Neural (XFeat + LK — Anti-Drift)", "hybrid_xfeat"),
    ("Hybrid Full (XFeat + Silhouette — All-Round)", "hybrid_full"),
    ("Silhouette / Contour (SRT3D — Textureless)", "silhouette"),
    ("Optical Flow (Fast LK — Classic)", "lk"),
]

TRACK_RES_OPTIONS = [
    ("Auto 1080p (Fast 4K)", 1920),
    ("Full Native (1:1)", 0),
    ("720p (Ultra Fast)", 1280),
]

PLATE_ENHANCE_OPTIONS = [
    ("Standard (Default CLAHE)", "standard"),
    ("Skin Detail (Blue/Green Boost)", "skin_detail"),
    ("Flat Log / Low-Light Boost", "high_contrast"),
]

AE_SCALE_OPTIONS = [
    ("1x (Native cm)", 1.0),
    ("10x", 10.0),
    ("50x", 50.0),
    ("100x (Compact AE)", 100.0),
]

FACE_DAMPING_OPTIONS = [
    ("Responsive (Fast Mouth/Blinks)", 0.20, 0.06),
    ("Balanced (Default)", 0.42, 0.12),
    ("Smooth (Low Jitter)", 0.75, 0.20),
]

RESHAPE_RIGIDITY_OPTIONS = [
    ("Flexible — Hug Pins (1.5)", 1.5),
    ("Balanced — Recommended (3.5)", 3.5),
    ("Strict Anatomy (7.0)", 7.0),
    ("PCA Only — No Elastic (12.0)", 12.0),
]

MESH_WARP_STIFFNESS_OPTIONS = [
    ("Absolute Lock (100% Pixel Glue — Default)", "absolute_lock"),
    ("Elastic Skin (Face / Body)", "elastic_skin"),
    ("Soft Cloth / Loose Fabric", "soft_cloth"),
    ("Smooth Low-Jitter (Subtle Motion)", "smooth_low_jitter"),
]

MESH_WARP_BAKE_OPTIONS = [
    ("Auto-Adaptive SVD (<= 0.05mm, Fast)", "adaptive_svd"),
    ("Lossless Full-Rank (0.000mm Exact)", "lossless"),
]

LENS_PRESETS = [
    ("No Distortion (Standard 35-85mm)", 0.0, 0.0),
    ("Slight Wide (24-28mm)", -0.04, 0.0),
    ("Wide-Angle (16-20mm)", -0.12, 0.02),
    ("Action Cam / GoPro", -0.25, 0.06),
    ("Custom", None, None),
]


def get_maya_main_window() -> Optional[QtWidgets.QWidget]:
    ptr = omui.MQtUtil.mainWindow()
    if ptr is not None:
        return wrapInstance(int(ptr), QtWidgets.QWidget)
    return None


class _BadgeMenuBar(QtWidgets.QMenuBar):
    """MenuBar that draws a crisp red unread notification dot on the Help menu."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._help_action: Optional[QtGui.QAction] = None
        self._show_help_badge: bool = False

    def set_help_action(self, action) -> None:
        self._help_action = action

    def set_help_badge(self, visible: bool) -> None:
        if self._show_help_badge != bool(visible):
            self._show_help_badge = bool(visible)
            self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self._show_help_badge or self._help_action is None:
            return
        rect = self.actionGeometry(self._help_action)
        if rect.isNull():
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        cx = rect.right() - 5
        cy = rect.top() + 6
        painter.setPen(QtGui.QPen(QtGui.QColor("#2b2b2b"), 1.2))
        painter.setBrush(QtGui.QColor("#ff3b30"))
        painter.drawEllipse(QtCore.QPointF(cx, cy), 4.2, 4.2)
        painter.end()


class GeoTrackerWindow(QtWidgets.QDialog):
    WINDOW_TITLE = f"Maya GeoTracker v{updater.CURRENT_VERSION}"
    _update_checked_sig = QtCore.Signal(dict)
    _update_install_done_sig = QtCore.Signal(bool, str)

    def __init__(self, parent=None):
        super().__init__(parent or get_maya_main_window())
        self.setObjectName("mayaGeoTrackerMainWindow")
        self.setWindowTitle(self.WINDOW_TITLE)
        self.setMinimumWidth(560)
        self.setWindowFlags(self.windowFlags() ^ QtCore.Qt.WindowContextHelpButtonHint)

        self.state = state_mod.GeoTrackerState.instance()
        self._time_job_id: Optional[int] = None
        self._scene_job_id: Optional[int] = None
        self._fps_job_id: Optional[int] = None
        self._mask_painter_dlg = None
        self._export_dlg: Optional[QtWidgets.QDialog] = None
        self._latest_update_info: Optional[dict] = None
        self._update_checking: bool = False
        self._last_bs_ui_key = None
        self._gate_cache_cam = ""
        self._gate_cache_result = (True, "Gate OK")

        self._build_ui()
        self._connect_signals()
        self._update_checked_sig.connect(self._on_update_check_result)
        self._update_install_done_sig.connect(self._on_update_install_done)

        self.state.add_listener(self._refresh_ui)
        if not self.state.pins and self.state.load_from_scene():
            self._ensure_pin_overlay()
        self._init_scene_fps()
        self._populate_cameras()
        self._sync_timeline_range()
        self._install_script_jobs()
        self._refresh_ui()

        # Silently check GitHub Releases for a newer version shortly after startup
        QtCore.QTimer.singleShot(900, lambda: self._check_updates_async(manual=False))

    # ------------------------------------------------------------------
    # UI Construction (Menu Bar + Compact Header + 5 Clean Tabs + Status Bar)
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = QtWidgets.QVBoxLayout(self)
        root.setSpacing(6)
        root.setContentsMargins(8, 4, 8, 8)

        # === Top Menu Bar (File -> Export Settings, Help -> Updates / About) ===
        self.menu_bar = _BadgeMenuBar(self)
        self.menu_bar.setStyleSheet(
            "QMenuBar { background-color: #323232; border-bottom: 1px solid #484848; }"
            "QMenuBar::item { padding: 3px 10px; background: transparent; }"
            "QMenuBar::item:selected { background-color: #4b5563; border-radius: 2px; }"
        )

        file_menu = self.menu_bar.addMenu("File")
        self.export_menu_act = file_menu.addAction(icons.get_icon("export"), "Export Settings...")
        self.export_menu_act.setShortcut("Ctrl+E")

        help_menu = self.menu_bar.addMenu("Help")
        self.menu_bar.set_help_action(help_menu.menuAction())
        self.check_update_act = help_menu.addAction("Check for Updates...")
        self.open_github_act = help_menu.addAction("Open GitHub Repository")
        help_menu.addSeparator()
        self.about_act = help_menu.addAction("About Maya GeoTracker...")
        root.setMenuBar(self.menu_bar)

        # === Persistent Top Header ===
        header_grp = QtWidgets.QGroupBox("Scene & Footage")
        header_layout = QtWidgets.QGridLayout(header_grp)
        header_layout.setSpacing(5)
        header_layout.setContentsMargins(8, 8, 8, 8)

        header_layout.addWidget(QtWidgets.QLabel("FPS:"), 0, 0)
        self.fps_combo = QtWidgets.QComboBox()
        for label, unit in camera_utils.FPS_OPTIONS:
            self.fps_combo.addItem(label, unit)
        self.sync_gate_btn = QtWidgets.QPushButton("Gate OK")
        self.sync_gate_btn.setIcon(icons.get_icon("camera"))
        self.sync_gate_btn.setFixedWidth(98)
        header_layout.addWidget(self.fps_combo, 0, 1)
        header_layout.addWidget(self.sync_gate_btn, 0, 2)

        mode_row = QtWidgets.QHBoxLayout()
        mode_row.setSpacing(8)
        self.mode_obj_rb = QtWidgets.QRadioButton("Track Object")
        self.mode_cam_rb = QtWidgets.QRadioButton("Track Camera")
        self.mode_obj_rb.setChecked(self.state.track_mode != "camera")
        self.mode_cam_rb.setChecked(self.state.track_mode == "camera")
        mode_row.addWidget(self.mode_obj_rb)
        mode_row.addWidget(self.mode_cam_rb)
        header_layout.addWidget(QtWidgets.QLabel("Mode:"), 1, 0)
        header_layout.addLayout(mode_row, 1, 1, 1, 2)

        self.load_plate_btn = QtWidgets.QPushButton("Load Video (.mp4/.mov) or Image Sequence & Auto-Create Camera...")
        self.load_plate_btn.setIcon(icons.get_icon("film"))
        self.load_plate_btn.setStyleSheet("background-color: #2d5a3c; color: white; font-weight: bold;")
        self.load_plate_btn.setMinimumHeight(28)
        header_layout.addWidget(self.load_plate_btn, 2, 0, 1, 3)

        root.addWidget(header_grp)

        # === Main Tab Widget ===
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setIconSize(QtCore.QSize(13, 13))
        self.tabs.setStyleSheet("QTabBar::tab { padding: 4px 7px; }")
        self.tabs.addTab(self._build_track_tab(), icons.get_icon("pin"), "Track")
        self.tabs.addTab(self._build_masks_tab(), icons.get_icon("mask"), "Masks")
        self.tabs.addTab(self._build_optics_tab(), icons.get_icon("optics"), "Optics")
        self.tabs.addTab(self._build_facetrack_tab(), icons.get_icon("face"), "FaceTrack")
        self.tabs.addTab(self._build_mesh_warp_tab(), icons.get_icon("mesh"), "Mesh Warp")
        root.addWidget(self.tabs, 1)

        # Build Export Settings dialog upfront so all widget attributes exist immediately
        self._export_dlg = self._build_export_dialog()

        # === Persistent Progress & Status Bar ===
        self.track_progress = QtWidgets.QProgressBar()
        self.track_progress.setValue(0)
        self.track_progress.setVisible(False)
        self.track_progress.setFixedHeight(16)
        root.addWidget(self.track_progress)

        self.status_label = QtWidgets.QLabel(self.state.last_status)
        self.status_label.setStyleSheet(
            "color: #cccccc; padding: 5px 7px; background: #2b2b2b; border-radius: 3px;"
        )
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

    def _build_track_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setSpacing(6)
        layout.setContentsMargins(6, 6, 6, 6)

        # --- Camera & Target Mesh ---
        scene_grp = QtWidgets.QGroupBox("Camera & Target Mesh")
        sg = QtWidgets.QGridLayout(scene_grp)
        sg.setSpacing(5)

        sg.addWidget(QtWidgets.QLabel("Camera:"), 0, 0)
        self.cam_combo = QtWidgets.QComboBox()
        self.active_cam_btn = QtWidgets.QPushButton("Active View")
        self.active_cam_btn.setIcon(icons.get_icon("camera"))
        sg.addWidget(self.cam_combo, 0, 1)
        sg.addWidget(self.active_cam_btn, 0, 2)

        sg.addWidget(QtWidgets.QLabel("Target Mesh:"), 1, 0)
        self.mesh_edit = QtWidgets.QLineEdit()
        self.mesh_edit.setReadOnly(True)
        self.mesh_edit.setPlaceholderText("Pick mesh or create a preset below...")
        self.pick_mesh_btn = QtWidgets.QPushButton("From Selection")
        self.pick_mesh_btn.setIcon(icons.get_icon("mesh"))
        sg.addWidget(self.mesh_edit, 1, 1)
        sg.addWidget(self.pick_mesh_btn, 1, 2)

        sg.addWidget(QtWidgets.QLabel("Quick Preset:"), 2, 0)
        self.preset_combo = QtWidgets.QComboBox()
        self.preset_combo.setMinimumWidth(135)
        self.preset_combo.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self._refresh_preset_combo()
        preset_btns = QtWidgets.QHBoxLayout()
        preset_btns.setSpacing(3)
        self.create_preset_btn = QtWidgets.QPushButton("Create")
        self.add_custom_preset_btn = QtWidgets.QPushButton("+Custom")
        self.add_custom_preset_btn.setToolTip(
            "Add your own .obj/.fbx/.ma/.mb head or object mesh into assets/custom/ presets"
        )
        self.center_geo_btn = QtWidgets.QPushButton("Center")
        self.center_geo_btn.setIcon(icons.get_icon("center"))
        self.center_geo_btn.setToolTip("Move target mesh to center of camera view (KeenTools Center Geo)")
        self.auto_align_btn = QtWidgets.QPushButton("Auto-Face")
        self.auto_align_btn.setIcon(icons.get_icon("face"))
        self.auto_align_btn.setMinimumWidth(88)
        self.auto_align_btn.setToolTip("1-Click Auto-Align Head/Face Mask onto detected face in current frame")
        self.auto_align_btn.setStyleSheet("background-color: #2f5d80; color: white; font-weight: bold; padding: 4px 7px;")
        for pb in (self.create_preset_btn, self.add_custom_preset_btn, self.center_geo_btn, self.auto_align_btn):
            if pb is not self.auto_align_btn:
                pb.setStyleSheet("padding: 4px 6px;")
        preset_btns.addWidget(self.create_preset_btn)
        preset_btns.addWidget(self.add_custom_preset_btn)
        preset_btns.addWidget(self.center_geo_btn)
        preset_btns.addWidget(self.auto_align_btn)
        sg.addWidget(self.preset_combo, 2, 1)
        sg.addLayout(preset_btns, 2, 2)
        layout.addWidget(scene_grp)

        # --- Display & Interactive Pinning ---
        pin_grp = QtWidgets.QGroupBox("Display && Interactive Pinning")
        pl = QtWidgets.QVBoxLayout(pin_grp)
        pl.setSpacing(5)

        disp_strip = QtWidgets.QFrame()
        disp_strip.setObjectName("dispStrip")
        disp_strip.setStyleSheet(
            "QFrame#dispStrip { background-color: #364552; border: 1px dashed #2fd1e6; border-radius: 3px; }"
        )
        disp_row = QtWidgets.QHBoxLayout(disp_strip)
        disp_row.setContentsMargins(6, 3, 6, 3)
        disp_row.setSpacing(6)

        self.hidden_line_cb = QtWidgets.QCheckBox("Hidden-Line")
        self.hidden_line_cb.setChecked(False)
        self.hidden_line_cb.setToolTip(
            "Uses native Maya useBackground + Wireframe on Shaded so occluded edges behind\n"
            "the nose, cheek, or lips are cleanly clipped while 100% of the footage stays visible."
        )
        self.cull_backface_cb = QtWidgets.QCheckBox("Front-Only")
        self.cull_backface_cb.setChecked(True)
        self.cull_backface_cb.setToolTip("Hide back-facing wireframe polygons (backfaceCulling = 3)")
        self.wire_color_combo = QtWidgets.QComboBox()
        self.wire_color_combo.addItems(list(display_utils.WIRE_COLOR_PRESETS.keys()))
        self.wire_color_combo.setMinimumWidth(104)
        self.wire_bright_val = QtWidgets.QLabel("40%")
        self.wire_bright_val.setFixedWidth(28)
        self.wire_bright_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.wire_bright_slider.setRange(10, 100)
        self.wire_bright_slider.setValue(40)
        self.wire_bright_slider.setMinimumWidth(60)
        self.restore_disp_btn = QtWidgets.QPushButton("Restore")
        self.restore_disp_btn.setToolTip("Restore original mesh material, backfaceCulling, color & viewport mode")
        self.restore_disp_btn.setFixedWidth(56)

        disp_row.addWidget(self.hidden_line_cb)
        disp_row.addWidget(self.cull_backface_cb)
        disp_row.addWidget(self.wire_color_combo, 1)
        disp_row.addWidget(self.wire_bright_val)
        disp_row.addWidget(self.wire_bright_slider, 1)
        disp_row.addWidget(self.restore_disp_btn)
        pl.addWidget(disp_strip)

        self.toggle_tool_btn = QtWidgets.QPushButton(
            "Activate Pin Tool   (LMB: Pin  |  Shift+LMB: Del  |  Alt+Drag: Cam)"
        )
        self.toggle_tool_btn.setIcon(icons.get_icon("pin"))
        self.toggle_tool_btn.setCheckable(True)
        self.toggle_tool_btn.setMinimumHeight(32)
        self.toggle_tool_btn.setStyleSheet(
            "QPushButton { background-color: #225b8c; color: #ffffff; font-weight: bold; border: 1px solid #4a8fc4; border-radius: 3px; }"
            "QPushButton:hover { background-color: #2a6da6; }"
            "QPushButton:pressed { background-color: #19456b; }"
        )
        pl.addWidget(self.toggle_tool_btn)

        cb_row = QtWidgets.QHBoxLayout()
        self.auto_solve_cb = QtWidgets.QCheckBox("Auto-Solve")
        self.auto_solve_cb.setChecked(self.state.auto_solve)
        self.auto_key_cb = QtWidgets.QCheckBox("Auto-Key")
        self.auto_key_cb.setChecked(self.state.auto_keyframe)
        self.est_focal_cb = QtWidgets.QCheckBox("Est. Focal (6+ pins)")
        self.est_focal_cb.setToolTip(
            "Estimate camera focal length when unknown (requires 6+ well-spread pins, clamped 18-200mm). "
            "Leave OFF once focal length is known."
        )
        self.est_focal_cb.setChecked(self.state.estimate_focal)
        cb_row.addWidget(self.auto_solve_cb)
        cb_row.addWidget(self.auto_key_cb)
        cb_row.addWidget(self.est_focal_cb)
        pl.addLayout(cb_row)

        solve_row = QtWidgets.QHBoxLayout()
        solve_row.setSpacing(4)
        self.undo_btn = QtWidgets.QPushButton("Undo")
        self.undo_btn.setIcon(icons.get_icon("undo"))
        self.undo_btn.setFixedWidth(62)
        self.redo_btn = QtWidgets.QPushButton("Redo")
        self.redo_btn.setIcon(icons.get_icon("redo"))
        self.redo_btn.setFixedWidth(62)
        self.prev_pin_frame_btn = QtWidgets.QPushButton("< Pin")
        self.next_pin_frame_btn = QtWidgets.QPushButton("Pin >")
        self.del_pin_key_btn = QtWidgets.QPushButton("Del Key")
        self.del_pin_key_btn.setToolTip("Delete Pin Keyframe & Maya transform key at current frame")
        self.solve_btn = QtWidgets.QPushButton("Solve")
        self.keyframe_btn = QtWidgets.QPushButton("Key Mesh")
        solve_row.addWidget(self.undo_btn)
        solve_row.addWidget(self.redo_btn)
        solve_row.addWidget(self.prev_pin_frame_btn)
        solve_row.addWidget(self.next_pin_frame_btn)
        solve_row.addWidget(self.del_pin_key_btn)
        solve_row.addStretch()
        solve_row.addWidget(self.solve_btn)
        solve_row.addWidget(self.keyframe_btn)
        pl.addLayout(solve_row)

        # Clickable Pinned Frames bar
        keys_bar_row = QtWidgets.QHBoxLayout()
        keys_bar_row.addWidget(QtWidgets.QLabel("Pinned Frames:"))
        self.pin_keys_scroll = QtWidgets.QScrollArea()
        self.pin_keys_scroll.setWidgetResizable(True)
        self.pin_keys_scroll.setFixedHeight(30)
        self.pin_keys_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.pin_keys_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.pin_keys_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.pin_keys_container = QtWidgets.QWidget()
        self.pin_keys_layout = QtWidgets.QHBoxLayout(self.pin_keys_container)
        self.pin_keys_layout.setContentsMargins(0, 0, 0, 0)
        self.pin_keys_layout.setSpacing(4)
        self.pin_keys_scroll.setWidget(self.pin_keys_container)
        keys_bar_row.addWidget(self.pin_keys_scroll, 1)
        pl.addLayout(keys_bar_row)

        self.pins_table = QtWidgets.QTableWidget(0, 4)
        self.pins_table.setHorizontalHeaderLabels(["Pin", "Local 3D", "Err (px)", ""])
        self.pins_table.verticalHeader().setVisible(False)
        self.pins_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.pins_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.pins_table.horizontalHeader().setStretchLastSection(False)
        self.pins_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        self.pins_table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.pins_table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeToContents)
        self.pins_table.horizontalHeader().setSectionResizeMode(3, QtWidgets.QHeaderView.Fixed)
        self.pins_table.setColumnWidth(3, 30)
        self.pins_table.setMinimumHeight(95)
        self.pins_table.setMaximumHeight(135)
        pl.addWidget(self.pins_table)

        table_btns = QtWidgets.QHBoxLayout()
        self.error_label = QtWidgets.QLabel("F1 | 0 pins")
        self.error_label.setStyleSheet("font-weight: bold;")
        self.clear_frame_pins_btn = QtWidgets.QPushButton("Clear Frame")
        self.clear_all_pins_btn = QtWidgets.QPushButton("Clear All")
        table_btns.addWidget(self.error_label)
        table_btns.addStretch()
        table_btns.addWidget(self.clear_frame_pins_btn)
        table_btns.addWidget(self.clear_all_pins_btn)
        pl.addLayout(table_btns)
        layout.addWidget(pin_grp)

        # --- Auto-Track, Analyze & Refine ---
        track_grp = QtWidgets.QGroupBox("Auto-Track & Refine")
        tl = QtWidgets.QVBoxLayout(track_grp)
        tl.setSpacing(5)

        range_row = QtWidgets.QHBoxLayout()
        range_row.setSpacing(5)
        range_row.addWidget(QtWidgets.QLabel("Start:"))
        self.start_frame_spin = QtWidgets.QSpinBox()
        self.start_frame_spin.setRange(-100000, 100000)
        range_row.addWidget(self.start_frame_spin)
        range_row.addWidget(QtWidgets.QLabel("End:"))
        self.end_frame_spin = QtWidgets.QSpinBox()
        self.end_frame_spin.setRange(-100000, 100000)
        range_row.addWidget(self.end_frame_spin)
        self.sync_range_btn = QtWidgets.QPushButton("From Timeline")
        range_row.addWidget(self.sync_range_btn)
        range_row.addWidget(QtWidgets.QLabel("Res:"))
        self.track_res_combo = QtWidgets.QComboBox()
        for label, max_dim in TRACK_RES_OPTIONS:
            self.track_res_combo.addItem(label, max_dim)
        self.track_res_combo.setToolTip(
            "Proxy resolution for Optical Flow tracking (4K shots run 4x faster at Auto 1080p with identical Maya camera space)"
        )
        range_row.addWidget(self.track_res_combo, 1)
        tl.addLayout(range_row)

        engine_row = QtWidgets.QHBoxLayout()
        engine_row.setSpacing(5)
        engine_row.addWidget(QtWidgets.QLabel("Engine:"))
        self.track_engine_combo = QtWidgets.QComboBox()
        for label, key in TRACK_ENGINE_OPTIONS:
            self.track_engine_combo.addItem(label, key)
        self.track_engine_combo.setToolTip(
            "3D Rigid Object Tracking Engine:\n"
            "- Hybrid Neural (XFeat + LK): XFeat ONNX + Bidirectional LK + Keyframe Anchors (resists drift & motion blur).\n"
            "- Hybrid Full (XFeat + Silhouette): Fuses XFeat + LK + SRT3D contour tracking.\n"
            "- Silhouette / Contour (SRT3D): For textureless/glossy objects; auto-snaps to Tab 2 Smart Select AI mask when 'Invert Mask' is ON.\n"
            "- Optical Flow (Fast LK): Classic fast corner tracker."
        )
        engine_row.addWidget(self.track_engine_combo, 1)
        engine_row.addWidget(QtWidgets.QLabel("Enhance:"))
        self.plate_enhance_combo = QtWidgets.QComboBox()
        for label, key in PLATE_ENHANCE_OPTIONS:
            self.plate_enhance_combo.addItem(label, key)
        self.plate_enhance_combo.setToolTip(
            "Internal RAM pre-processing for Optical Flow & XFeat (never alters Viewport or MediaPipe RGB):\n"
            "- Standard: Normal grayscale + mild CLAHE.\n"
            "- Skin Detail: Blue/Green channel mix + denoise + local micro-contrast for smooth skin.\n"
            "- Flat Log / Low-Light: Percentile stretch + strong CLAHE."
        )
        engine_row.addWidget(self.plate_enhance_combo, 1)
        tl.addLayout(engine_row)

        analyze_row = QtWidgets.QHBoxLayout()
        analyze_row.setSpacing(5)
        self.analyze_btn = QtWidgets.QPushButton("Pre-Cache Shot to RAM (Faster Track / Refine)")
        self.analyze_btn.setIcon(icons.get_icon("ram"))
        self.analyze_btn.setToolTip(
            "Optional: Pre-loads frames into RAM once (zero disk I/O).\n"
            "Recommended for 2K/4K or long PNG sequences before Track / Refine.\n"
            "Click 'Clear' when finished to free RAM."
        )
        self.analyze_btn.setStyleSheet("background-color: #4b3f72; color: white; font-weight: bold;")
        self.clear_cache_btn = QtWidgets.QPushButton("Clear")
        self.clear_cache_btn.setToolTip("Free pre-cached frames from RAM")
        self.clear_cache_btn.setFixedWidth(52)
        self.cache_lbl = QtWidgets.QLabel("0f cached")
        self.cache_lbl.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        analyze_row.addWidget(self.analyze_btn, 1)
        analyze_row.addWidget(self.clear_cache_btn)
        analyze_row.addWidget(self.cache_lbl)
        tl.addLayout(analyze_row)

        transport_row = QtWidgets.QHBoxLayout()
        track_btn_style = (
            "QPushButton { background-color: #1f7a6e; color: white; font-weight: bold; padding: 4px 8px; }"
            "QPushButton:hover { background-color: #269688; }"
            "QPushButton:pressed { background-color: #165950; }"
        )
        self.track_back_btn = QtWidgets.QPushButton("Track Back")
        self.track_back_btn.setIcon(icons.get_icon("track_back"))
        self.track_back_btn.setStyleSheet(track_btn_style)
        self.track_back_btn.setMinimumHeight(28)
        self.step_back_btn = QtWidgets.QPushButton("< -1")
        self.step_back_btn.setMinimumHeight(28)
        self.step_fwd_btn = QtWidgets.QPushButton("+1 >")
        self.step_fwd_btn.setMinimumHeight(28)
        self.track_fwd_btn = QtWidgets.QPushButton("Track Fwd")
        self.track_fwd_btn.setIcon(icons.get_icon("track_fwd"))
        self.track_fwd_btn.setStyleSheet(track_btn_style)
        self.track_fwd_btn.setMinimumHeight(28)
        self.stop_track_btn = QtWidgets.QPushButton("Stop")
        self.stop_track_btn.setIcon(icons.get_icon("stop"))
        self.stop_track_btn.setMinimumHeight(28)
        self.stop_track_btn.setEnabled(False)
        self.stop_track_btn.setStyleSheet("background-color: #8b2626; color: white; font-weight: bold;")
        transport_row.addWidget(self.track_back_btn)
        transport_row.addWidget(self.step_back_btn)
        transport_row.addWidget(self.step_fwd_btn)
        transport_row.addWidget(self.track_fwd_btn)
        transport_row.addWidget(self.stop_track_btn)
        tl.addLayout(transport_row)

        self.refine_btn = QtWidgets.QPushButton("Refine Between Pin Keys (Bidirectional Zero-Drift)")
        self.refine_btn.setIcon(icons.get_icon("refine"))
        self.refine_btn.setStyleSheet("background-color: #1f5c8a; color: white; font-weight: bold;")
        self.refine_btn.setMinimumHeight(26)
        tl.addWidget(self.refine_btn)

        smooth_row = QtWidgets.QHBoxLayout()
        smooth_row.addWidget(QtWidgets.QLabel("Smooth:"))
        self.smooth_win_spin = QtWidgets.QSpinBox()
        self.smooth_win_spin.setRange(3, 51)
        self.smooth_win_spin.setSingleStep(2)
        self.smooth_win_spin.setValue(5)
        smooth_row.addWidget(self.smooth_win_spin)
        self.smooth_btn = QtWidgets.QPushButton("Smooth Track")
        self.smooth_btn.setIcon(icons.get_icon("smooth"))
        self.worst_frame_btn = QtWidgets.QPushButton("Jump Worst Frame")
        self.worst_frame_btn.setIcon(icons.get_icon("warning"))
        self.worst_frame_btn.setToolTip(
            "Jump to the lowest-confidence tracked frame (fewest Optical Flow inliers) to place a corrective Pin Key"
        )
        smooth_row.addWidget(self.smooth_btn, 1)
        smooth_row.addWidget(self.worst_frame_btn)
        tl.addLayout(smooth_row)

        layout.addWidget(track_grp)
        return tab

    def _build_masks_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setSpacing(10)
        layout.setContentsMargins(8, 10, 8, 10)

        # --- 1. Surface Mask ---
        surf_grp = QtWidgets.QGroupBox("1. Surface Mask (Exclude Faces on Target Mesh)")
        sl = QtWidgets.QVBoxLayout(surf_grp)
        surf_desc = QtWidgets.QLabel(
            "Select moving faces (F11) directly on your mesh (e.g. blinking eyes, talking mouth) "
            "so the tracker only locks onto rigid regions (nose, forehead, cheeks)."
        )
        surf_desc.setWordWrap(True)
        surf_desc.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        sl.addWidget(surf_desc)

        surf_row = QtWidgets.QHBoxLayout()
        self.excl_faces_btn = QtWidgets.QPushButton("Exclude Selected Faces")
        self.sel_excl_btn = QtWidgets.QPushButton("Select Excluded")
        self.clear_excl_btn = QtWidgets.QPushButton("Clear")
        self.excl_count_lbl = QtWidgets.QLabel("0 faces")
        self.excl_count_lbl.setStyleSheet("font-weight: bold; color: #7fd4ff;")
        surf_row.addWidget(self.excl_faces_btn)
        surf_row.addWidget(self.sel_excl_btn)
        surf_row.addWidget(self.clear_excl_btn)
        surf_row.addWidget(self.excl_count_lbl)
        sl.addLayout(surf_row)

        face_preset_row = QtWidgets.QHBoxLayout()
        face_preset_row.addWidget(QtWidgets.QLabel("Face Presets:"))
        self.mask_hair_btn = QtWidgets.QPushButton("Hair/Forehead")
        self.mask_eyes_btn = QtWidgets.QPushButton("Eyes")
        self.mask_mouth_btn = QtWidgets.QPushButton("Mouth/Nose")
        self.mask_rigid_face_btn = QtWidgets.QPushButton("Auto Rigid Face")
        self.mask_rigid_face_btn.setStyleSheet("background-color: #2f5d80; color: white; font-weight: bold;")
        self.mask_hair_btn.setToolTip("Exclude forehead & upper scalp occluded by bangs/hair (Head / Face Mask)")
        self.mask_eyes_btn.setToolTip("Exclude blinking eyelids & orbital sockets")
        self.mask_mouth_btn.setToolTip("Exclude moving lips, nostrils & soft chin pad (keeps rigid upper nose bridge)")
        self.mask_rigid_face_btn.setToolTip("Exclude Hair/Forehead + Eyes + Mouth/Nose, leaving rigid nose bridge & cheeks")
        face_preset_row.addWidget(self.mask_hair_btn)
        face_preset_row.addWidget(self.mask_eyes_btn)
        face_preset_row.addWidget(self.mask_mouth_btn)
        face_preset_row.addWidget(self.mask_rigid_face_btn)
        sl.addLayout(face_preset_row)

        layout.addWidget(surf_grp)

        # --- 2. 2D Occlusion Mask ---
        m2d_grp = QtWidgets.QGroupBox("2. 2D Occlusion Mask (Paint / Roto Matte / Alpha Sequence)")
        m2l = QtWidgets.QVBoxLayout(m2d_grp)
        m2d_desc = QtWidgets.QLabel(
            "Paint an occlusion mask directly on your footage inside Maya, OR load a B&W / RGBA Alpha "
            "image/sequence (White or Opaque = ignored). Check 'Sequence' for per-frame masks."
        )
        m2d_desc.setWordWrap(True)
        m2d_desc.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        m2l.addWidget(m2d_desc)

        m2d_paint_row = QtWidgets.QHBoxLayout()
        self.paint_mask2d_btn = QtWidgets.QPushButton("Paint 2D Mask & Auto-Roto...")
        self.paint_mask2d_btn.setIcon(icons.get_icon("wand"))
        self.paint_mask2d_btn.setStyleSheet("background-color: #2f5d80; color: white; font-weight: bold;")
        self.paint_mask2d_btn.setMinimumHeight(28)
        self.paint_mask2d_btn.setToolTip(
            "Open Interactive 2D Mask Painter & Auto-Roto (Hands/Skin, AI Person, AI Object, Smart GrabCut Snap & Auto-Track All Frames)"
        )
        self.seq_mask2d_cb = QtWidgets.QCheckBox("Sequence")
        self.seq_mask2d_cb.setToolTip("When checked, each frame looks only for its own numbered mask file (no fallback)")
        m2d_paint_row.addWidget(self.paint_mask2d_btn, 1)
        m2d_paint_row.addWidget(self.seq_mask2d_cb)
        m2l.addLayout(m2d_paint_row)

        m2d_row = QtWidgets.QHBoxLayout()
        self.mask2d_edit = QtWidgets.QLineEdit()
        self.mask2d_edit.setReadOnly(True)
        self.mask2d_edit.setPlaceholderText("No 2D mask loaded...")
        self.load_mask2d_btn = QtWidgets.QPushButton("Load File...")
        self.inv_mask2d_cb = QtWidgets.QCheckBox("Invert")
        self.clear_mask2d_btn = QtWidgets.QPushButton("Clear")
        m2d_row.addWidget(self.mask2d_edit, 1)
        m2d_row.addWidget(self.load_mask2d_btn)
        m2d_row.addWidget(self.inv_mask2d_cb)
        m2d_row.addWidget(self.clear_mask2d_btn)
        m2l.addLayout(m2d_row)
        layout.addWidget(m2d_grp)

        # --- 3. 3D Occlusion Blockers ---
        m3d_grp = QtWidgets.QGroupBox("3. 3D Occlusion Blockers (Hands / Mics / Props)")
        m3l = QtWidgets.QVBoxLayout(m3d_grp)
        m3d_desc = QtWidgets.QLabel(
            "Place rough 3D meshes in front of your Target Mesh (between Camera and subject) "
            "to block foreground obstacles. No 3D mesh collision needed — works by camera line-of-sight."
        )
        m3d_desc.setWordWrap(True)
        m3d_desc.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        m3l.addWidget(m3d_desc)

        m3d_row = QtWidgets.QHBoxLayout()
        self.occ3d_edit = QtWidgets.QLineEdit()
        self.occ3d_edit.setReadOnly(True)
        self.occ3d_edit.setPlaceholderText("No 3D blocker meshes added...")
        self.add_occ3d_btn = QtWidgets.QPushButton("Add Selected Mesh")
        self.clear_occ3d_btn = QtWidgets.QPushButton("Clear")
        m3d_row.addWidget(self.occ3d_edit, 1)
        m3d_row.addWidget(self.add_occ3d_btn)
        m3d_row.addWidget(self.clear_occ3d_btn)
        m3l.addLayout(m3d_row)
        layout.addWidget(m3d_grp)

        layout.addStretch()
        return tab

    def _build_optics_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setSpacing(10)
        layout.setContentsMargins(8, 10, 8, 10)

        # --- 1. Zoom Shot Tracking ---
        zoom_grp = QtWidgets.QGroupBox("1. Zoom Shot Tracking (Variable Focal Length)")
        zl = QtWidgets.QVBoxLayout(zoom_grp)
        self.track_zoom_cb = QtWidgets.QCheckBox("Track Variable Focal Length per Frame (Zoom Shots)")
        self.track_zoom_cb.setChecked(self.state.track_focal_length)
        zl.addWidget(self.track_zoom_cb)
        zoom_desc = QtWidgets.QLabel(
            "Leave unchecked for prime/fixed lenses. Enable only when the lens actively zooms in or out "
            "during the shot — automatically keyframes cameraShape.focalLength."
        )
        zoom_desc.setWordWrap(True)
        zoom_desc.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        zl.addWidget(zoom_desc)
        layout.addWidget(zoom_grp)

        # --- 2. Lens Distortion (Human-Friendly!) ---
        lens_grp = QtWidgets.QGroupBox("2. Lens Distortion (Wide-Angle / GoPro Calibration)")
        ll = QtWidgets.QGridLayout(lens_grp)
        ll.setSpacing(6)

        lens_desc = QtWidgets.QLabel(
            "Standard 35–85mm lenses need 0.00 (No Distortion). For wide-angle lenses (16–24mm) or GoPro "
            "where straight lines bow outward, pick a preset or auto-estimate from 6+ Pins."
        )
        lens_desc.setWordWrap(True)
        lens_desc.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        ll.addWidget(lens_desc, 0, 0, 1, 3)

        ll.addWidget(QtWidgets.QLabel("Lens Preset:"), 1, 0)
        self.lens_preset_combo = QtWidgets.QComboBox()
        for name, _k1, _k2 in LENS_PRESETS:
            self.lens_preset_combo.addItem(name)
        ll.addWidget(self.lens_preset_combo, 1, 1, 1, 2)

        ll.addWidget(QtWidgets.QLabel("Barrel / Pincushion (k1):"), 2, 0)
        self.k1_spin = QtWidgets.QDoubleSpinBox()
        self.k1_spin.setRange(-0.6, 0.6)
        self.k1_spin.setSingleStep(0.01)
        self.k1_spin.setDecimals(4)
        ll.addWidget(self.k1_spin, 2, 1)
        k1_hint = QtWidgets.QLabel("(-) Barrel / Fisheye,  (+) Pincushion")
        k1_hint.setStyleSheet("color: #999999; font-size: 11px;")
        ll.addWidget(k1_hint, 2, 2)

        ll.addWidget(QtWidgets.QLabel("Edge Curve (k2):"), 3, 0)
        self.k2_spin = QtWidgets.QDoubleSpinBox()
        self.k2_spin.setRange(-0.4, 0.4)
        self.k2_spin.setSingleStep(0.01)
        self.k2_spin.setDecimals(4)
        ll.addWidget(self.k2_spin, 3, 1)
        k2_hint = QtWidgets.QLabel("Fine corner bend (usually 0.00)")
        k2_hint.setStyleSheet("color: #999999; font-size: 11px;")
        ll.addWidget(k2_hint, 3, 2)

        lens_btns = QtWidgets.QHBoxLayout()
        self.est_lens_btn = QtWidgets.QPushButton("Auto-Estimate from 6+ Pins")
        self.reset_lens_btn = QtWidgets.QPushButton("Reset to 0 (No Distortion)")
        lens_btns.addWidget(self.est_lens_btn)
        lens_btns.addWidget(self.reset_lens_btn)
        ll.addLayout(lens_btns, 4, 0, 1, 3)
        layout.addWidget(lens_grp)

        # --- 3. Axis Locks ---
        lock_grp = QtWidgets.QGroupBox("3. Lock Transform Axes (Constrain Motion)")
        lkl = QtWidgets.QVBoxLayout(lock_grp)
        lock_desc = QtWidgets.QLabel(
            "Lock any axis you want to keep fixed during Pinning & Tracking. "
            "(Leave all unchecked for normal 3D head/object tracking. Locking TZ auto-compensates X/Y.)"
        )
        lock_desc.setWordWrap(True)
        lock_desc.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        lkl.addWidget(lock_desc)

        self.lock_cbs = {}
        t_row = QtWidgets.QHBoxLayout()
        t_row.addWidget(QtWidgets.QLabel("Translate:"))
        for axis in ("tx", "ty", "tz"):
            cb = QtWidgets.QCheckBox(axis.upper())
            cb.setChecked(self.state.locked_axes.get(axis, False))
            self.lock_cbs[axis] = cb
            t_row.addWidget(cb)
        t_row.addStretch()
        lkl.addLayout(t_row)

        r_row = QtWidgets.QHBoxLayout()
        r_row.addWidget(QtWidgets.QLabel("Rotate:   "))
        for axis in ("rx", "ry", "rz"):
            cb = QtWidgets.QCheckBox(axis.upper())
            cb.setChecked(self.state.locked_axes.get(axis, False))
            self.lock_cbs[axis] = cb
            r_row.addWidget(cb)
        r_row.addStretch()
        self.unlock_all_btn = QtWidgets.QPushButton("Unlock All")
        r_row.addWidget(self.unlock_all_btn)
        lkl.addLayout(r_row)

        layout.addWidget(lock_grp)
        layout.addStretch()
        return tab

    def _build_facetrack_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setSpacing(7)
        layout.setContentsMargins(8, 8, 8, 8)

        # --- 1. Reshape Face (KeenTools FaceBuilder 3DMM) ---
        rs_grp = QtWidgets.QGroupBox("1. Reshape Face (FaceBuilder 3DMM Shape Fitting)")
        rsl = QtWidgets.QVBoxLayout(rs_grp)
        rsl.setSpacing(5)
        rs_desc = QtWidgets.QLabel(
            "Pin eyes, nose, lips, chin or jaw on 1 or multiple angles (front + 3/4 / profile), "
            "or use 1-click AI 478-landmark Auto-Reshape with Symmetric 3DMM PCA + Local Elastic Surface Fit."
        )
        rs_desc.setWordWrap(True)
        rs_desc.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        rsl.addWidget(rs_desc)

        rs_opt_row = QtWidgets.QHBoxLayout()
        self.live_reshape_cb = QtWidgets.QCheckBox("Live Reshape on Pin Drag (4+ pins)")
        self.live_reshape_cb.setChecked(self.state.live_reshape_face)
        self.reshape_status_lbl = QtWidgets.QLabel("Neutral")
        self.reshape_status_lbl.setStyleSheet("color: #7fd4ff; font-weight: bold;")
        rs_opt_row.addWidget(self.live_reshape_cb, 1)
        rs_opt_row.addWidget(self.reshape_status_lbl)
        rsl.addLayout(rs_opt_row)

        rs_flags_row = QtWidgets.QHBoxLayout()
        self.reshape_sym_cb = QtWidgets.QCheckBox("Lock Symmetry")
        self.reshape_sym_cb.setChecked(getattr(self.state, "reshape_lock_symmetry", True))
        self.reshape_sym_cb.setToolTip(
            "Enforce exact left-right facial symmetry during 3DMM PCA and Local Elastic RBF deformation"
        )
        self.reshape_focal_cb = QtWidgets.QCheckBox("Est. Focal")
        self.reshape_focal_cb.setChecked(getattr(self.state, "reshape_estimate_focal", False))
        self.reshape_focal_cb.setToolTip(
            "Jointly estimate camera focal length during Auto-Reshape and Pin Reshape (ideal for unknown lenses)"
        )
        self.fit_expr_reshape_cb = QtWidgets.QCheckBox("Fit Expressions")
        self.fit_expr_reshape_cb.setChecked(getattr(self.state, "reshape_fit_expressions", False))
        self.fit_expr_reshape_cb.setToolTip(
            "Jointly solve facial expressions (jawOpen, smiles, blinks) alongside anatomy. "
            "Keep OFF on neutral faces for cleanest bone proportions; turn ON for wide open-mouth or smiling frames."
        )
        rs_flags_row.addWidget(self.reshape_sym_cb)
        rs_flags_row.addWidget(self.reshape_focal_cb)
        rs_flags_row.addWidget(self.fit_expr_reshape_cb)
        rs_flags_row.addStretch()
        rsl.addLayout(rs_flags_row)

        rs_rig_row = QtWidgets.QHBoxLayout()
        rs_rig_row.addWidget(QtWidgets.QLabel("Rigidity:"))
        self.reshape_rigidity_combo = QtWidgets.QComboBox()
        for label, r_val in RESHAPE_RIGIDITY_OPTIONS:
            self.reshape_rigidity_combo.addItem(label, r_val)
        self.reshape_rigidity_combo.setCurrentIndex(1)
        rs_rig_row.addWidget(self.reshape_rigidity_combo, 1)
        rsl.addLayout(rs_rig_row)

        auto_rs_row = QtWidgets.QHBoxLayout()
        self.auto_reshape_cur_btn = QtWidgets.QPushButton("Auto-Reshape (This Frame)")
        self.auto_reshape_cur_btn.setStyleSheet("background-color: #2d5a3c; color: white; font-weight: bold;")
        self.auto_reshape_cur_btn.setMinimumHeight(28)
        self.auto_reshape_cur_btn.setToolTip(
            "1-Click AI 478-landmark (256x256) face detection & symmetric 3DMM + Elastic surface fitting on current frame"
        )
        self.auto_reshape_multi_btn = QtWidgets.QPushButton("Auto-Reshape (Multi-Frame)")
        self.auto_reshape_multi_btn.setStyleSheet("background-color: #1f7a6e; color: white; font-weight: bold;")
        self.auto_reshape_multi_btn.setMinimumHeight(28)
        self.auto_reshape_multi_btn.setToolTip(
            "Sample up to 5 frames across Start..End and fit 3D facial proportions from multiple angles automatically"
        )
        auto_rs_row.addWidget(self.auto_reshape_cur_btn)
        auto_rs_row.addWidget(self.auto_reshape_multi_btn)
        rsl.addLayout(auto_rs_row)

        rs_btn_row = QtWidgets.QHBoxLayout()
        self.reshape_face_btn = QtWidgets.QPushButton("Reshape Face from Pins (Multi-Angle)")
        self.reshape_face_btn.setStyleSheet("background-color: #1f5c8a; color: white; font-weight: bold;")
        self.reshape_face_btn.setMinimumHeight(28)
        self.reset_shape_btn = QtWidgets.QPushButton("Reset Shape")
        self.reset_shape_btn.setMinimumHeight(28)
        rs_btn_row.addWidget(self.reshape_face_btn, 1)
        rs_btn_row.addWidget(self.reset_shape_btn)
        rsl.addLayout(rs_btn_row)
        layout.addWidget(rs_grp)

        # --- 2. BlendShape Setup ---
        bs_grp = QtWidgets.QGroupBox("2. BlendShape Setup (FACS / Facial Expressions)")
        bl = QtWidgets.QVBoxLayout(bs_grp)
        bl.setSpacing(5)
        bs_desc = QtWidgets.QLabel(
            "Track facial expressions on top of rigid head tracking. "
            "Use your own BlendShape rig or attach 50+ Light-Stage FACS targets in 1 click."
        )
        bs_desc.setWordWrap(True)
        bs_desc.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        bl.addWidget(bs_desc)

        bs_row = QtWidgets.QHBoxLayout()
        bs_row.addWidget(QtWidgets.QLabel("BlendShape:"))
        self.bs_node_edit = QtWidgets.QLineEdit()
        self.bs_node_edit.setReadOnly(True)
        self.bs_node_edit.setPlaceholderText("None detected on Target Mesh...")
        self.detect_bs_btn = QtWidgets.QPushButton("Detect")
        self.auto_bs_btn = QtWidgets.QPushButton("Create Auto Face BlendShapes")
        self.auto_bs_btn.setStyleSheet("background-color: #2f5d80; color: white; font-weight: bold;")
        self.rebuild_bs_btn = QtWidgets.QPushButton("Rebuild Full FACS")
        self.rebuild_bs_btn.setToolTip(
            "Replace existing BlendShape node with the full 53-target ICT Light-Stage FACS set (preserves Reshape)"
        )
        bs_row.addWidget(self.bs_node_edit, 1)
        bs_row.addWidget(self.detect_bs_btn)
        bl.addLayout(bs_row)
        bs_btn_row = QtWidgets.QHBoxLayout()
        bs_btn_row.addWidget(self.auto_bs_btn, 1)
        bs_btn_row.addWidget(self.rebuild_bs_btn)
        bl.addLayout(bs_btn_row)

        self.bs_targets_list = QtWidgets.QListWidget()
        self.bs_targets_list.setMaximumHeight(110)
        bl.addWidget(self.bs_targets_list)

        tgt_btns = QtWidgets.QHBoxLayout()
        self.bs_all_btn = QtWidgets.QPushButton("Select All")
        self.bs_none_btn = QtWidgets.QPushButton("Select None")
        self.bs_count_lbl = QtWidgets.QLabel("0 active")
        self.bs_count_lbl.setStyleSheet("color: #7fd4ff; font-weight: bold;")
        tgt_btns.addWidget(self.bs_all_btn)
        tgt_btns.addWidget(self.bs_none_btn)
        tgt_btns.addStretch()
        tgt_btns.addWidget(self.bs_count_lbl)
        bl.addLayout(tgt_btns)
        layout.addWidget(bs_grp)

        # --- 3. Track & Smooth Expressions ---
        run_grp = QtWidgets.QGroupBox("3. Track & Smooth Facial Expressions")
        rl = QtWidgets.QVBoxLayout(run_grp)

        opt_row = QtWidgets.QHBoxLayout()
        opt_row.addWidget(QtWidgets.QLabel("Neutral Frame:"))
        self.face_neutral_spin = QtWidgets.QSpinBox()
        self.face_neutral_spin.setRange(-100000, 100000)
        self.face_neutral_spin.setValue(self.state.face_neutral_frame)
        self.set_neutral_btn = QtWidgets.QPushButton("Current")
        opt_row.addWidget(self.face_neutral_spin)
        opt_row.addWidget(self.set_neutral_btn)
        opt_row.addWidget(QtWidgets.QLabel("Damping:"))
        self.face_damping_combo = QtWidgets.QComboBox()
        for label, _sm, _nu in FACE_DAMPING_OPTIONS:
            self.face_damping_combo.addItem(label)
        self.face_damping_combo.setCurrentIndex(1)
        opt_row.addWidget(self.face_damping_combo, 1)
        rl.addLayout(opt_row)

        expr_flags_row = QtWidgets.QHBoxLayout()
        self.face_sym_cb = QtWidgets.QCheckBox("Symmetry Coupling (3/4 View)")
        self.face_sym_cb.setChecked(bool(getattr(self.state, "face_symmetry_coupling", True)))
        self.face_sym_cb.setToolTip(
            "Gently couples occluded far-side L/R expression pairs (noseSneer, browDown, cheekSquint) on 3/4 views"
        )
        self.face_refine_rigid_cb = QtWidgets.QCheckBox("Joint Micro-Pose Refine")
        self.face_refine_rigid_cb.setChecked(bool(getattr(self.state, "face_refine_rigid", False)))
        self.face_refine_rigid_cb.setToolTip(
            "Simultaneously absorb small residual rigid head drift on non-pinned frames while solving expressions"
        )
        expr_flags_row.addWidget(self.face_sym_cb)
        expr_flags_row.addWidget(self.face_refine_rigid_cb)
        expr_flags_row.addStretch()
        rl.addLayout(expr_flags_row)

        track_expr_row = QtWidgets.QHBoxLayout()
        self.track_expr_btn = QtWidgets.QPushButton("Track Expressions (Start..End)")
        self.track_expr_btn.setStyleSheet("background-color: #1f7a6e; color: white; font-weight: bold;")
        self.track_expr_btn.setMinimumHeight(28)
        self.track_both_btn = QtWidgets.QPushButton("Track Rigid + Expressions")
        self.track_both_btn.setStyleSheet("background-color: #1f5c8a; color: white; font-weight: bold;")
        self.track_both_btn.setMinimumHeight(28)
        track_expr_row.addWidget(self.track_expr_btn)
        track_expr_row.addWidget(self.track_both_btn)
        rl.addLayout(track_expr_row)

        post_row = QtWidgets.QHBoxLayout()
        self.smooth_expr_btn = QtWidgets.QPushButton("Smooth Expressions")
        self.reset_expr_btn = QtWidgets.QPushButton("Reset Expressions to 0")
        post_row.addWidget(self.smooth_expr_btn)
        post_row.addWidget(self.reset_expr_btn)
        rl.addLayout(post_row)
        layout.addWidget(run_grp)

        layout.addStretch()
        return tab

    def _build_mesh_warp_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setSpacing(8)
        layout.setContentsMargins(6, 6, 6, 6)

        # --- Group 1: Brush / Soft-Selection Region Weights ---
        reg_grp = QtWidgets.QGroupBox("1. Warp Region (Brush / Soft-Selection Weights)")
        rl = QtWidgets.QVBoxLayout(reg_grp)
        rl.setSpacing(5)

        reg_desc = QtWidgets.QLabel(
            "Paint or soft-select moving regions (cheeks, nose, lips, eyelids, cloth, hands). "
            "Vertices deform directly onto footage pixel motion and bake cleanly into a native "
            "Maya blendShape (`geoTrack_surfaceWarpBS`) evaluated AFTER `geoTrack_faceBS`."
        )
        reg_desc.setWordWrap(True)
        reg_desc.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        rl.addWidget(reg_desc)

        btn_row1 = QtWidgets.QHBoxLayout()
        self.mw_paint_btn = QtWidgets.QPushButton("Paint / Edit Brush")
        self.mw_paint_btn.setStyleSheet("background-color: #2f5d80; color: white; font-weight: bold;")
        self.mw_paint_btn.setMinimumHeight(26)
        self.mw_paint_btn.setToolTip(
            "Enter Vertex Mode with Soft-Selection & Paint Select Brush.\n"
            "Automatically loads existing region: Shift+Drag to add, Ctrl+Drag to erase, B+Drag to resize brush."
        )
        self.mw_add_sel_btn = QtWidgets.QPushButton("+ Add Region")
        self.mw_add_sel_btn.setStyleSheet("background-color: #2d6b45; color: white; font-weight: bold;")
        self.mw_add_sel_btn.setMinimumHeight(26)
        self.mw_add_sel_btn.setToolTip(
            "Merge current selection into the existing warp region (max(old, new)) without losing previously painted areas"
        )
        self.mw_erase_sel_btn = QtWidgets.QPushButton("- Erase Region")
        self.mw_erase_sel_btn.setStyleSheet("background-color: #8a3b2e; color: white; font-weight: bold;")
        self.mw_erase_sel_btn.setMinimumHeight(26)
        self.mw_erase_sel_btn.setToolTip(
            "Subtract selected vertices from the warp region (soft-feathered erase or rigid 0.0 pin) without repainting"
        )
        self.mw_set_sel_btn = QtWidgets.QPushButton("Set (Replace)")
        self.mw_set_sel_btn.setStyleSheet("background-color: #3d5466; color: white; font-weight: bold;")
        self.mw_set_sel_btn.setMinimumHeight(26)
        self.mw_set_sel_btn.setToolTip(
            "Replace entire warp region with current soft-selection (or auto-feather hard vertex/edge/face selection 3 rings)"
        )
        btn_row1.addWidget(self.mw_paint_btn)
        btn_row1.addWidget(self.mw_add_sel_btn)
        btn_row1.addWidget(self.mw_erase_sel_btn)
        btn_row1.addWidget(self.mw_set_sel_btn)
        rl.addLayout(btn_row1)

        btn_row2 = QtWidgets.QHBoxLayout()
        self.mw_auto_face_btn = QtWidgets.QPushButton("Auto Face Skin")
        self.mw_auto_face_btn.setToolTip(
            "Auto-build smooth ICT-FaceKit face skin weights (hair/forehead/neck pinned at 0.0)"
        )
        self.mw_smooth_w_btn = QtWidgets.QPushButton("Smooth Border")
        self.mw_smooth_w_btn.setToolTip("Apply 2-pass Laplacian feathering to smooth the warp weight boundary")
        self.mw_preview_btn = QtWidgets.QPushButton("Preview Weights")
        self.mw_preview_btn.setCheckable(True)
        self.mw_preview_btn.setToolTip("Display vertex weight heatmap: Blue=0 (rigid), Yellow=0.5, Red=1.0 (full warp)")
        self.mw_clear_btn = QtWidgets.QPushButton("Clear")
        btn_row2.addWidget(self.mw_auto_face_btn)
        btn_row2.addWidget(self.mw_smooth_w_btn)
        btn_row2.addWidget(self.mw_preview_btn)
        btn_row2.addWidget(self.mw_clear_btn)
        rl.addLayout(btn_row2)

        info_row = QtWidgets.QHBoxLayout()
        self.mw_count_lbl = QtWidgets.QLabel("0 active verts")
        self.mw_count_lbl.setStyleSheet("color: #7fd4ff; font-weight: bold;")
        self.mw_node_lbl = QtWidgets.QLabel("No warp deformer")
        self.mw_node_lbl.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        info_row.addWidget(self.mw_count_lbl)
        info_row.addStretch()
        info_row.addWidget(self.mw_node_lbl)
        rl.addLayout(info_row)
        layout.addWidget(reg_grp)

        # --- Group 2: Non-Rigid Surface Warp Solver ---
        sol_grp = QtWidgets.QGroupBox("2. Surface Mesh Warp Tracker (Zero-Slip DIS + Anchor + MP478/GLR729)")
        sl = QtWidgets.QVBoxLayout(sol_grp)
        sl.setSpacing(6)

        opt_row = QtWidgets.QHBoxLayout()
        opt_row.addWidget(QtWidgets.QLabel("Ref Frame:"))
        self.mw_ref_spin = QtWidgets.QSpinBox()
        self.mw_ref_spin.setRange(-100000, 100000)
        self.mw_ref_spin.setValue(int(getattr(self.state, "mesh_warp_ref_frame", 1)))
        self.mw_ref_cur_btn = QtWidgets.QPushButton("Current")
        opt_row.addWidget(self.mw_ref_spin)
        opt_row.addWidget(self.mw_ref_cur_btn)
        opt_row.addWidget(QtWidgets.QLabel("Stiffness:"))
        self.mw_stiff_combo = QtWidgets.QComboBox()
        for label, key in MESH_WARP_STIFFNESS_OPTIONS:
            self.mw_stiff_combo.addItem(label, key)
        opt_row.addWidget(self.mw_stiff_combo, 1)
        sl.addLayout(opt_row)

        flags_row = QtWidgets.QHBoxLayout()
        self.mw_photo_cb = QtWidgets.QCheckBox("Photometric Patch (Mocha-Style)")
        self.mw_photo_cb.setChecked(bool(getattr(self.state, "mesh_warp_use_photometric", True)))
        self.mw_photo_cb.setToolTip(
            "Direct 7x7 Inverse Compositional intensity alignment against Ref Frame (locks smooth skin, cloth & hands)"
        )
        self.mw_ref_anchor_cb = QtWidgets.QCheckBox("Ref Anchor")
        self.mw_ref_anchor_cb.setChecked(bool(getattr(self.state, "mesh_warp_ref_anchor", True)))
        self.mw_ref_anchor_cb.setToolTip(
            "Direct LK + NCC anchor from Reference Frame prevents long-shot accumulation drift"
        )
        self.mw_lock_lm_cb = QtWidgets.QCheckBox("Landmark Lock (MP478/GLR)")
        self.mw_lock_lm_cb.setChecked(bool(getattr(self.state, "mesh_warp_lock_landmarks", True)))
        self.mw_lock_lm_cb.setToolTip(
            "Add exact MediaPipe 478 (ICT-FaceKit) or Google GLR-Small 729 (GNM Head) landmark constraints"
        )
        flags_row.addWidget(self.mw_photo_cb)
        flags_row.addWidget(self.mw_ref_anchor_cb)
        flags_row.addWidget(self.mw_lock_lm_cb)
        flags_row.addStretch()
        sl.addLayout(flags_row)

        bake_row = QtWidgets.QHBoxLayout()
        bake_row.addWidget(QtWidgets.QLabel("Bake Mode:"))
        self.mw_bake_combo = QtWidgets.QComboBox()
        for label, key in MESH_WARP_BAKE_OPTIONS:
            self.mw_bake_combo.addItem(label, key)
        self.mw_bake_combo.setToolTip(
            "Auto-Adaptive SVD: compact portable BlendShape (<= 0.05mm, up to 120 modes).\n"
            "Lossless Full-Rank: exact 0.000mm self-contained BlendShape (crash-proof, full Relax/Smooth/Envelope/.abc support)."
        )
        bake_row.addWidget(self.mw_bake_combo, 1)
        sl.addLayout(bake_row)

        self.mw_track_btn = QtWidgets.QPushButton("Track Mesh Warp (Start..End)")
        self.mw_track_btn.setStyleSheet("background-color: #1f7a6e; color: white; font-weight: bold;")
        self.mw_track_btn.setMinimumHeight(32)
        sl.addWidget(self.mw_track_btn)

        post_row = QtWidgets.QHBoxLayout()
        self.mw_relax_btn = QtWidgets.QPushButton("Relax Surface (Mesh)")
        self.mw_relax_btn.setToolTip(
            "Spatially relax baked warp surface across all frames (removes crinkling/pinching without re-tracking — click again for stronger smoothing)"
        )
        self.mw_smooth_btn = QtWidgets.QPushButton("Smooth Curves (Time)")
        self.mw_smooth_btn.setToolTip(
            "Temporal Savitzky-Golay smoothing on warp animation curves (reduces frame-to-frame jitter)"
        )
        self.mw_remove_btn = QtWidgets.QPushButton("Reset / Remove Warp")
        post_row.addWidget(self.mw_relax_btn)
        post_row.addWidget(self.mw_smooth_btn)
        post_row.addWidget(self.mw_remove_btn)
        sl.addLayout(post_row)

        env_row = QtWidgets.QHBoxLayout()
        env_row.addWidget(QtWidgets.QLabel("Warp Strength (Envelope):"))
        self.mw_env_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.mw_env_slider.setRange(0, 100)
        self.mw_env_slider.setValue(100)
        self.mw_env_val_lbl = QtWidgets.QLabel("100%")
        self.mw_env_val_lbl.setFixedWidth(38)
        env_row.addWidget(self.mw_env_slider, 1)
        env_row.addWidget(self.mw_env_val_lbl)
        sl.addLayout(env_row)

        layout.addWidget(sol_grp)

        # --- Group 3: Corrective Sculpt Layer (Non-Destructive geoTrack_correctiveBS) ---
        kf_grp = QtWidgets.QGroupBox("3. Corrective Sculpt Layer (geoTrack_correctiveBS)")
        kl = QtWidgets.QVBoxLayout(kf_grp)
        kl.setSpacing(5)

        kf_desc = QtWidgets.QLabel(
            "Sculpt directly on any frame with Grab / Smooth / Relax Brush, then click '+ Sculpt Fix'. "
            "Fixes live in their own top BlendShape (never overwritten by re-tracking) with smooth "
            "auto-crossfade animation curves editable in Maya's Graph Editor."
        )
        kf_desc.setWordWrap(True)
        kf_desc.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        kl.addWidget(kf_desc)

        sculpt_row = QtWidgets.QHBoxLayout()
        self.mw_grab_brush_btn = QtWidgets.QPushButton("Grab Brush")
        self.mw_grab_brush_btn.setStyleSheet("background-color: #2f5d80; color: white; font-weight: bold;")
        self.mw_grab_brush_btn.setToolTip(
            "Maya Grab Sculpt Brush — smoothly drag mouth corners, cheeks & eyelids\n"
            "(B+Drag resize, M+Drag strength, Shift+Drag smooth, Mirror OFF)"
        )
        self.mw_smooth_brush_btn = QtWidgets.QPushButton("Smooth Brush")
        self.mw_smooth_brush_btn.setStyleSheet("background-color: #2d6b66; color: white;")
        self.mw_smooth_brush_btn.setToolTip(
            "Maya Smooth Sculpt Brush — gently smooth local surface crinkles on current frame"
        )
        self.mw_relax_brush_btn = QtWidgets.QPushButton("Relax Brush")
        self.mw_relax_brush_btn.setStyleSheet("background-color: #46586e; color: white;")
        self.mw_relax_brush_btn.setToolTip(
            "Maya Relax Sculpt Brush — relax stretched mesh topology while preserving silhouette"
        )
        self.mw_exit_brush_btn = QtWidgets.QPushButton("Exit Brush")
        self.mw_exit_brush_btn.setToolTip("Return to Maya Object Select Tool")
        sculpt_row.addWidget(self.mw_grab_brush_btn)
        sculpt_row.addWidget(self.mw_smooth_brush_btn)
        sculpt_row.addWidget(self.mw_relax_brush_btn)
        sculpt_row.addWidget(self.mw_exit_brush_btn)
        kl.addLayout(sculpt_row)

        kf_btn_row = QtWidgets.QHBoxLayout()
        self.mw_mark_key_btn = QtWidgets.QPushButton("+ Sculpt Fix")
        self.mw_mark_key_btn.setStyleSheet("background-color: #9e7314; color: white; font-weight: bold;")
        self.mw_mark_key_btn.setToolTip(
            "Auto-commits active brush, writes exact delta into geoTrack_correctiveBS.fix_F<frame>,\n"
            "and creates smooth 0 -> 1 -> 0 crossfade keys (click again to overwrite cleanly)."
        )
        kf_btn_row.addWidget(self.mw_mark_key_btn, 1)
        kf_btn_row.addWidget(QtWidgets.QLabel("Fade ±:"))
        self.mw_fade_spin = QtWidgets.QSpinBox()
        self.mw_fade_spin.setRange(1, 30)
        self.mw_fade_spin.setValue(8)
        self.mw_fade_spin.setFixedWidth(48)
        self.mw_fade_spin.setToolTip("Smooth crossfade range (frames) on each side of a Sculpt Fix")
        kf_btn_row.addWidget(self.mw_fade_spin)
        self.mw_del_key_btn = QtWidgets.QPushButton("Del Fix")
        self.mw_clear_keys_btn = QtWidgets.QPushButton("Clear Fixes")
        self.mw_graph_editor_btn = QtWidgets.QPushButton("Graph Editor")
        self.mw_graph_editor_btn.setStyleSheet("background-color: #1f5c8a; color: white; font-weight: bold;")
        self.mw_graph_editor_btn.setToolTip("Select geoTrack_correctiveBS and open Maya Graph Editor")
        kf_btn_row.addWidget(self.mw_del_key_btn)
        kf_btn_row.addWidget(self.mw_clear_keys_btn)
        kf_btn_row.addWidget(self.mw_graph_editor_btn)
        kl.addLayout(kf_btn_row)

        wk_bar_row = QtWidgets.QHBoxLayout()
        wk_bar_row.addWidget(QtWidgets.QLabel("Sculpt Fixes:"))
        self.mw_keys_scroll = QtWidgets.QScrollArea()
        self.mw_keys_scroll.setWidgetResizable(True)
        self.mw_keys_scroll.setFixedHeight(28)
        self.mw_keys_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.mw_keys_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.mw_keys_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.mw_keys_container = QtWidgets.QWidget()
        self.mw_keys_layout = QtWidgets.QHBoxLayout(self.mw_keys_container)
        self.mw_keys_layout.setContentsMargins(0, 0, 0, 0)
        self.mw_keys_layout.setSpacing(4)
        self.mw_keys_scroll.setWidget(self.mw_keys_container)
        wk_bar_row.addWidget(self.mw_keys_scroll, 1)
        kl.addLayout(wk_bar_row)

        fix_env_row = QtWidgets.QHBoxLayout()
        fix_env_row.addWidget(QtWidgets.QLabel("Fix Strength:"))
        self.mw_fix_env_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.mw_fix_env_slider.setRange(0, 100)
        self.mw_fix_env_slider.setValue(100)
        self.mw_fix_env_lbl = QtWidgets.QLabel("100%")
        self.mw_fix_env_lbl.setFixedWidth(38)
        fix_env_row.addWidget(self.mw_fix_env_slider, 1)
        fix_env_row.addWidget(self.mw_fix_env_lbl)
        kl.addLayout(fix_env_row)

        layout.addWidget(kf_grp)
        layout.addStretch()
        return tab

    def _build_export_dialog(self) -> QtWidgets.QDialog:
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle(f"Export Settings — {self.WINDOW_TITLE}")
        dlg.setMinimumWidth(480)
        dlg.setWindowFlags(dlg.windowFlags() ^ QtCore.Qt.WindowContextHelpButtonHint)
        layout = QtWidgets.QVBoxLayout(dlg)
        layout.setSpacing(10)
        layout.setContentsMargins(10, 10, 10, 10)

        # --- 1. Texture Builder (KeenTools TextureBuilder style) ---
        tex_grp = QtWidgets.QGroupBox("1. Texture Builder (Project Footage onto Mesh UVs)")
        tl = QtWidgets.QGridLayout(tex_grp)
        tl.setSpacing(6)

        tex_desc = QtWidgets.QLabel(
            "Project color footage back onto your tracked mesh UVs (automatically respects your 2D Occlusion Mask "
            "so multi-angle Pin Keyframes fill in clean-plate textures behind obstacles!)."
        )
        tex_desc.setWordWrap(True)
        tex_desc.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        tl.addWidget(tex_desc, 0, 0, 1, 3)

        tl.addWidget(QtWidgets.QLabel("Source Frames:"), 1, 0)
        self.tex_frames_combo = QtWidgets.QComboBox()
        self.tex_frames_combo.addItems([
            "Current Frame Only",
            "Blend All Pin Keyframes (Multi-Angle)",
        ])
        tl.addWidget(self.tex_frames_combo, 1, 1, 1, 2)

        tl.addWidget(QtWidgets.QLabel("Resolution:"), 2, 0)
        self.tex_res_combo = QtWidgets.QComboBox()
        self.tex_res_combo.addItems(["1024 x 1024 (1K)", "2048 x 2048 (2K)", "4096 x 4096 (4K)"])
        self.tex_res_combo.setCurrentIndex(1)
        self.tex_assign_rs_cb = QtWidgets.QCheckBox("Auto-Assign Redshift Material")
        self.tex_assign_rs_cb.setChecked(True)
        tl.addWidget(self.tex_res_combo, 2, 1)
        tl.addWidget(self.tex_assign_rs_cb, 2, 2)

        self.bake_tex_btn = QtWidgets.QPushButton("Bake Texture from Footage...")
        self.bake_tex_btn.setStyleSheet("background-color: #2d5a3c; color: white; font-weight: bold;")
        self.bake_tex_btn.setMinimumHeight(30)
        tl.addWidget(self.bake_tex_btn, 3, 0, 1, 3)
        layout.addWidget(tex_grp)

        # --- 2. 1-Click VFX Pipeline Export ---
        exp_grp = QtWidgets.QGroupBox("2. VFX Pipeline Export (Camera + Tracked Mesh)")
        el = QtWidgets.QVBoxLayout(exp_grp)
        exp_desc = QtWidgets.QLabel(
            "Exports using the Start/End frame range from Tab 1. "
            "Alembic & FBX include both Camera and Target Mesh; Nuke .chan exports the active tracked node + vFOV."
        )
        exp_desc.setWordWrap(True)
        exp_desc.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        el.addWidget(exp_desc)

        exp_grid = QtWidgets.QGridLayout()
        exp_grid.setSpacing(5)
        self.exp_abc_btn = QtWidgets.QPushButton("Alembic (.abc) — Houdini / Nuke")
        self.exp_fbx_btn = QtWidgets.QPushButton("FBX (.fbx) — Houdini / Unreal")
        self.exp_chan_btn = QtWidgets.QPushButton("Nuke Camera (.chan)")
        self.exp_ae_btn = QtWidgets.QPushButton("After Effects (.ma + null_*)")
        self.exp_ae_btn.setStyleSheet("background-color: #3e3a6e; color: white; font-weight: bold;")
        exp_grid.addWidget(self.exp_abc_btn, 0, 0)
        exp_grid.addWidget(self.exp_fbx_btn, 0, 1)
        exp_grid.addWidget(self.exp_chan_btn, 1, 0)
        exp_grid.addWidget(self.exp_ae_btn, 1, 1)

        ae_scale_row = QtWidgets.QHBoxLayout()
        ae_scale_row.addWidget(QtWidgets.QLabel("AE World Scale:"))
        self.ae_scale_combo = QtWidgets.QComboBox()
        for label, sc_val in AE_SCALE_OPTIONS:
            self.ae_scale_combo.addItem(label, sc_val)
        self.ae_scale_combo.setToolTip(
            "Scale Camera & null_* world coordinates for After Effects (e.g. 50x / 100x makes Maya cm scenes compact for AE Particles/DOF)"
        )
        ae_scale_row.addWidget(self.ae_scale_combo, 1)
        exp_grid.addLayout(ae_scale_row, 2, 0, 1, 2)
        el.addLayout(exp_grid)
        layout.addWidget(exp_grp)

        # --- 3. 3D Attach Locators from Pins (v0.8) ---
        loc_grp = QtWidgets.QGroupBox("3. 3D Attach Locators from Pins (FX / Scars / Props)")
        ll = QtWidgets.QVBoxLayout(loc_grp)
        loc_desc = QtWidgets.QLabel(
            "Create Maya 3D Locators at every Pin's exact surface position (great for attaching particles, "
            "wounds, props, or exporting 3D nulls to Nuke / After Effects / Houdini)."
        )
        loc_desc.setWordWrap(True)
        loc_desc.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        ll.addWidget(loc_desc)

        loc_row = QtWidgets.QHBoxLayout()
        self.loc_live_btn = QtWidgets.QPushButton("Create Live Locators (Parented)")
        self.loc_bake_btn = QtWidgets.QPushButton("Bake World-Space Locators")
        loc_row.addWidget(self.loc_live_btn)
        loc_row.addWidget(self.loc_bake_btn)
        ll.addLayout(loc_row)
        layout.addWidget(loc_grp)

        close_row = QtWidgets.QHBoxLayout()
        close_row.addStretch()
        close_btn = QtWidgets.QPushButton("Close")
        close_btn.setFixedWidth(84)
        close_btn.clicked.connect(dlg.hide)
        close_row.addWidget(close_btn)
        layout.addLayout(close_row)
        return dlg

    # ------------------------------------------------------------------
    # Menu Bar Handlers (Export Settings, GitHub Auto-Update, About)
    # ------------------------------------------------------------------

    def _on_open_export_dialog(self):
        if self._export_dlg is None or not _qt_is_valid(self._export_dlg):
            self._export_dlg = self._build_export_dialog()
            self._connect_export_signals()
        self._refresh_ui()
        self._export_dlg.show()
        self._export_dlg.raise_()
        self._export_dlg.activateWindow()

    def _check_updates_async(self, manual: bool = False):
        if self._update_checking:
            return
        self._update_checking = True
        if manual:
            self.status_label.setText("Checking GitHub for updates...")

        def _worker():
            info = updater.check_for_update()
            info["_manual"] = manual
            self._update_checked_sig.emit(info)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_update_check_result(self, info: dict):
        self._update_checking = False
        manual = bool(info.get("_manual", False))
        self._latest_update_info = info

        if info.get("ok") and info.get("has_update"):
            self.menu_bar.set_help_badge(True)
            tag = info.get("tag_name", "")
            self.check_update_act.setText(f"● Update Available ({tag}) — Install...")
            self.status_label.setText(f"Update available: {tag} (click Help -> Check for Updates).")
            if manual:
                self._show_update_dialog(info)
        else:
            self.menu_bar.set_help_badge(False)
            self.check_update_act.setText("Check for Updates...")
            if manual:
                if not info.get("ok"):
                    QtWidgets.QMessageBox.warning(
                        self,
                        "Check for Updates",
                        f"Could not check GitHub for updates.\n\n{info.get('error', 'Unknown error')}",
                    )
                else:
                    QtWidgets.QMessageBox.information(
                        self,
                        "Up to Date",
                        f"You are running the latest version: v{updater.CURRENT_VERSION}.",
                    )

    def _show_update_dialog(self, info: dict):
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Maya GeoTracker — Update Available")
        dlg.setMinimumWidth(460)
        dlg.setWindowFlags(dlg.windowFlags() ^ QtCore.Qt.WindowContextHelpButtonHint)
        lay = QtWidgets.QVBoxLayout(dlg)
        lay.setSpacing(8)

        hdr = QtWidgets.QLabel(
            f"<b>New version available: {info.get('tag_name')}</b> "
            f"(Current: v{updater.CURRENT_VERSION})"
        )
        hdr.setStyleSheet("font-size: 13px; color: #7fd4ff;")
        lay.addWidget(hdr)

        notes = QtWidgets.QTextEdit()
        notes.setReadOnly(True)
        notes.setMaximumHeight(200)
        notes.setPlainText(info.get("release_notes") or "No release notes provided.")
        lay.addWidget(notes)

        self._upd_status_lbl = QtWidgets.QLabel("Your vendor/ dependencies and assets/custom/ will be preserved.")
        self._upd_status_lbl.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        self._upd_status_lbl.setWordWrap(True)
        lay.addWidget(self._upd_status_lbl)

        btn_row = QtWidgets.QHBoxLayout()
        open_btn = QtWidgets.QPushButton("Open Release Page")
        open_btn.clicked.connect(lambda: webbrowser.open(info.get("html_url") or f"{updater.REPO_URL}/releases"))
        install_btn = QtWidgets.QPushButton("Download && Auto-Install Update")
        install_btn.setStyleSheet("background-color: #2d5a3c; color: white; font-weight: bold;")
        close_btn = QtWidgets.QPushButton("Later")
        close_btn.clicked.connect(dlg.close)
        self._active_install_btn = install_btn

        def _do_install():
            install_btn.setEnabled(False)
            install_btn.setText("Downloading & Installing...")
            self._upd_status_lbl.setText("Downloading & installing update from GitHub...")
            zip_url = str(info.get("zip_url") or "")

            def _worker():
                ok, msg = updater.download_and_install_update(zip_url)
                self._update_install_done_sig.emit(ok, msg)

            threading.Thread(target=_worker, daemon=True).start()

        install_btn.clicked.connect(_do_install)
        btn_row.addWidget(open_btn)
        btn_row.addStretch()
        btn_row.addWidget(close_btn)
        btn_row.addWidget(install_btn)
        lay.addLayout(btn_row)
        self._active_update_dlg = dlg
        dlg.exec() if hasattr(dlg, "exec") else dlg.exec_()

    def _on_update_install_done(self, ok: bool, msg: str):
        dlg = getattr(self, "_active_update_dlg", None)
        btn = getattr(self, "_active_install_btn", None)
        if ok:
            self.menu_bar.set_help_badge(False)
            QtWidgets.QMessageBox.information(dlg or self, "Update Installed", msg)
            if dlg is not None:
                dlg.close()
        else:
            if btn is not None:
                btn.setEnabled(True)
                btn.setText("Download && Auto-Install Update")
            if getattr(self, "_upd_status_lbl", None) is not None:
                self._upd_status_lbl.setText(msg)
            QtWidgets.QMessageBox.warning(dlg or self, "Update Failed", msg)

    def _on_show_about(self):
        html = (
            f"<h3>Maya GeoTracker v{updater.CURRENT_VERSION}</h3>"
            "<p>Open-source 3D Object, Camera &amp; Face Tracking toolkit for Autodesk Maya.</p>"
            "<p><b>Author:</b> Stormvn (with AI assistance)</p>"
            '<p><b>Donate / Support:</b> <a href="mailto:Stormvn.tqd@gmail.com" style="color:#58b8ff;">Stormvn.tqd@gmail.com</a></p>'
            f'<p><b>GitHub:</b> <a href="{updater.REPO_URL}" style="color:#58b8ff;">{updater.REPO_URL}</a></p>'
        )
        msg = QtWidgets.QMessageBox(self)
        msg.setWindowTitle("About Maya GeoTracker")
        msg.setTextFormat(QtCore.Qt.RichText)
        msg.setText(html)
        msg.setStandardButtons(QtWidgets.QMessageBox.Ok)
        msg.exec() if hasattr(msg, "exec") else msg.exec_()

    # ------------------------------------------------------------------
    # Signals & Event Wiring
    # ------------------------------------------------------------------

    def _connect_signals(self):
        self.export_menu_act.triggered.connect(self._on_open_export_dialog)
        self.check_update_act.triggered.connect(lambda: self._check_updates_async(manual=True))
        self.open_github_act.triggered.connect(lambda: webbrowser.open(updater.REPO_URL))
        self.about_act.triggered.connect(self._on_show_about)

        self.fps_combo.currentIndexChanged.connect(self._on_fps_changed)
        self.sync_gate_btn.clicked.connect(self._on_sync_gate)
        self.mode_obj_rb.toggled.connect(self._on_track_mode_changed)
        self.load_plate_btn.clicked.connect(self._on_load_image_plane)

        self.pick_mesh_btn.clicked.connect(self._on_pick_mesh)
        self.create_preset_btn.clicked.connect(self._on_create_preset)
        self.add_custom_preset_btn.clicked.connect(self._on_add_custom_preset)
        self.center_geo_btn.clicked.connect(self._on_center_geo)
        self.auto_align_btn.clicked.connect(self._on_auto_align_face)
        self.active_cam_btn.clicked.connect(self._on_pick_active_cam)
        self.cam_combo.currentTextChanged.connect(self._on_camera_changed)

        self.cull_backface_cb.toggled.connect(self._on_display_changed)
        self.hidden_line_cb.toggled.connect(self._on_display_changed)
        self.wire_color_combo.currentTextChanged.connect(self._on_display_changed)
        self.wire_bright_slider.valueChanged.connect(self._on_wire_bright_changed)
        self.restore_disp_btn.clicked.connect(self._on_restore_display)

        self.toggle_tool_btn.clicked.connect(self._on_toggle_tool)
        self.auto_solve_cb.toggled.connect(lambda c: setattr(self.state, "auto_solve", c))
        self.auto_key_cb.toggled.connect(lambda c: setattr(self.state, "auto_keyframe", c))
        self.est_focal_cb.toggled.connect(lambda c: setattr(self.state, "estimate_focal", c))
        self.undo_btn.clicked.connect(self._on_undo)
        self.redo_btn.clicked.connect(self._on_redo)
        self.prev_pin_frame_btn.clicked.connect(lambda: self._jump_pin_frame(-1))
        self.next_pin_frame_btn.clicked.connect(lambda: self._jump_pin_frame(1))
        self.del_pin_key_btn.clicked.connect(self._on_delete_pin_key)
        self.solve_btn.clicked.connect(self._on_solve_now)
        self.keyframe_btn.clicked.connect(self._on_keyframe_mesh)
        self.clear_frame_pins_btn.clicked.connect(self._on_clear_frame_pins)
        self.clear_all_pins_btn.clicked.connect(self._on_clear_all_pins)

        for axis, cb in self.lock_cbs.items():
            cb.toggled.connect(lambda checked, a=axis: self._on_lock_axis_toggled(a, checked))
        self.unlock_all_btn.clicked.connect(self._on_unlock_all_axes)

        self.excl_faces_btn.clicked.connect(self._on_exclude_selected_faces)
        self.sel_excl_btn.clicked.connect(self._on_select_excluded_faces)
        self.clear_excl_btn.clicked.connect(self._on_clear_excluded_faces)
        self.mask_hair_btn.clicked.connect(lambda: self._on_apply_face_mask_preset("hair_forehead"))
        self.mask_eyes_btn.clicked.connect(lambda: self._on_apply_face_mask_preset("eyes"))
        self.mask_mouth_btn.clicked.connect(lambda: self._on_apply_face_mask_preset("mouth_nose"))
        self.mask_rigid_face_btn.clicked.connect(lambda: self._on_apply_face_mask_preset("rigid_face"))
        self.paint_mask2d_btn.clicked.connect(self._on_paint_mask_2d)
        self.seq_mask2d_cb.toggled.connect(self._on_seq_mask_2d_toggled)
        self.load_mask2d_btn.clicked.connect(self._on_load_mask_2d)
        self.inv_mask2d_cb.toggled.connect(self._on_invert_mask_2d)
        self.clear_mask2d_btn.clicked.connect(self._on_clear_mask_2d)
        self.add_occ3d_btn.clicked.connect(self._on_add_occ_3d)
        self.clear_occ3d_btn.clicked.connect(self._on_clear_occ_3d)

        self.sync_range_btn.clicked.connect(self._sync_timeline_range)
        self.track_engine_combo.currentIndexChanged.connect(self._on_track_engine_changed)
        self.track_res_combo.currentIndexChanged.connect(self._on_track_res_changed)
        self.plate_enhance_combo.currentIndexChanged.connect(self._on_plate_enhance_changed)
        self.track_zoom_cb.toggled.connect(self._on_track_zoom_toggled)
        self.lens_preset_combo.currentIndexChanged.connect(self._on_lens_preset_changed)
        self.k1_spin.valueChanged.connect(self._on_lens_changed)
        self.k2_spin.valueChanged.connect(self._on_lens_changed)
        self.est_lens_btn.clicked.connect(self._on_estimate_lens)
        self.reset_lens_btn.clicked.connect(self._on_reset_lens)
        self.analyze_btn.clicked.connect(self._on_analyze_shot)
        self.clear_cache_btn.clicked.connect(self._on_clear_cache)

        self.auto_reshape_cur_btn.clicked.connect(self._on_auto_reshape_current)
        self.auto_reshape_multi_btn.clicked.connect(self._on_auto_reshape_multi)
        self.live_reshape_cb.toggled.connect(self._on_live_reshape_toggled)
        self.reshape_sym_cb.toggled.connect(self._on_reshape_sym_toggled)
        self.reshape_focal_cb.toggled.connect(self._on_reshape_focal_toggled)
        self.fit_expr_reshape_cb.toggled.connect(self._on_fit_expr_reshape_toggled)
        self.reshape_rigidity_combo.currentIndexChanged.connect(self._on_reshape_rigidity_changed)
        self.reshape_face_btn.clicked.connect(self._on_reshape_face)
        self.reset_shape_btn.clicked.connect(self._on_reset_face_shape)

        self.detect_bs_btn.clicked.connect(self._on_detect_blendshapes)
        self.auto_bs_btn.clicked.connect(self._on_create_auto_blendshapes)
        self.rebuild_bs_btn.clicked.connect(self._on_rebuild_auto_blendshapes)
        self.face_sym_cb.toggled.connect(self._on_face_sym_toggled)
        self.face_refine_rigid_cb.toggled.connect(self._on_face_refine_rigid_toggled)
        self.bs_targets_list.itemChanged.connect(self._on_bs_target_item_changed)
        self.bs_all_btn.clicked.connect(lambda: self._set_all_bs_targets(True))
        self.bs_none_btn.clicked.connect(lambda: self._set_all_bs_targets(False))
        self.face_neutral_spin.valueChanged.connect(self._on_face_neutral_changed)
        self.set_neutral_btn.clicked.connect(self._on_set_neutral_current)
        self.track_expr_btn.clicked.connect(self._on_track_expressions)
        self.track_both_btn.clicked.connect(self._on_track_rigid_and_expressions)
        self.smooth_expr_btn.clicked.connect(self._on_smooth_expressions)
        self.reset_expr_btn.clicked.connect(self._on_reset_expressions)

        self.mw_paint_btn.clicked.connect(self._on_mw_paint_brush)
        self.mw_add_sel_btn.clicked.connect(self._on_mw_add_selection)
        self.mw_erase_sel_btn.clicked.connect(self._on_mw_erase_selection)
        self.mw_set_sel_btn.clicked.connect(self._on_mw_capture_selection)
        self.mw_auto_face_btn.clicked.connect(self._on_mw_auto_face_skin)
        self.mw_smooth_w_btn.clicked.connect(self._on_mw_smooth_weights)
        self.mw_preview_btn.toggled.connect(self._on_mw_preview_weights)
        self.mw_clear_btn.clicked.connect(self._on_mw_clear_weights)
        self.mw_ref_spin.valueChanged.connect(self._on_mw_ref_changed)
        self.mw_ref_cur_btn.clicked.connect(self._on_mw_set_ref_current)
        self.mw_stiff_combo.currentIndexChanged.connect(self._on_mw_stiffness_changed)
        self.mw_photo_cb.toggled.connect(self._on_mw_photo_toggled)
        self.mw_bake_combo.currentIndexChanged.connect(self._on_mw_bake_mode_changed)
        self.mw_ref_anchor_cb.toggled.connect(self._on_mw_ref_anchor_toggled)
        self.mw_lock_lm_cb.toggled.connect(self._on_mw_lock_lm_toggled)
        self.mw_track_btn.clicked.connect(self._on_mw_track_warp)
        self.mw_relax_btn.clicked.connect(self._on_mw_relax_warp)
        self.mw_smooth_btn.clicked.connect(self._on_mw_smooth_warp)
        self.mw_remove_btn.clicked.connect(self._on_mw_remove_warp)
        self.mw_env_slider.valueChanged.connect(self._on_mw_envelope_changed)
        self.mw_grab_brush_btn.clicked.connect(lambda: self._on_mw_sculpt_brush("Grab"))
        self.mw_smooth_brush_btn.clicked.connect(lambda: self._on_mw_sculpt_brush("Smooth"))
        self.mw_relax_brush_btn.clicked.connect(lambda: self._on_mw_sculpt_brush("Relax"))
        self.mw_exit_brush_btn.clicked.connect(self._on_mw_exit_sculpt_brush)
        self.mw_mark_key_btn.clicked.connect(self._on_mw_mark_key)
        self.mw_del_key_btn.clicked.connect(self._on_mw_del_key)
        self.mw_clear_keys_btn.clicked.connect(self._on_mw_clear_keys)
        self.mw_graph_editor_btn.clicked.connect(self._on_mw_open_graph_editor)
        self.mw_fix_env_slider.valueChanged.connect(self._on_mw_fix_env_changed)

        self.track_back_btn.clicked.connect(self._on_track_backward)
        self.step_back_btn.clicked.connect(lambda: self._on_track_step(-1))
        self.step_fwd_btn.clicked.connect(lambda: self._on_track_step(1))
        self.track_fwd_btn.clicked.connect(self._on_track_forward)
        self.stop_track_btn.clicked.connect(self._on_stop_tracking)
        self.refine_btn.clicked.connect(self._on_refine_between_pins)
        self.smooth_btn.clicked.connect(self._on_smooth_track)
        self.worst_frame_btn.clicked.connect(self._on_jump_worst_frame)

        self._connect_export_signals()

    def _connect_export_signals(self):
        self.bake_tex_btn.clicked.connect(self._on_bake_texture)
        self.exp_abc_btn.clicked.connect(self._on_export_alembic)
        self.exp_fbx_btn.clicked.connect(self._on_export_fbx)
        self.exp_chan_btn.clicked.connect(self._on_export_nuke_chan)
        self.exp_ae_btn.clicked.connect(self._on_export_after_effects)
        self.ae_scale_combo.currentIndexChanged.connect(self._on_ae_scale_changed)
        self.loc_live_btn.clicked.connect(lambda: self._on_create_pin_locators(False))
        self.loc_bake_btn.clicked.connect(lambda: self._on_create_pin_locators(True))

    # ------------------------------------------------------------------
    # Maya ScriptJobs & Scene Sync
    # ------------------------------------------------------------------

    def _install_script_jobs(self):
        try:
            self._time_job_id = cmds.scriptJob(
                event=["timeChanged", self._on_time_changed],
                protected=True,
            )
        except Exception:
            self._time_job_id = None
        try:
            self._scene_job_id = cmds.scriptJob(
                event=["SceneOpened", self._on_scene_opened],
                protected=True,
            )
        except Exception:
            self._scene_job_id = None
        try:
            self._fps_job_id = cmds.scriptJob(
                event=["timeUnitChanged", self._on_time_unit_changed],
                protected=True,
            )
        except Exception:
            self._fps_job_id = None

    def _on_time_unit_changed(self):
        self._select_fps_unit_in_combo(camera_utils.get_maya_fps_unit())

    def _init_scene_fps(self):
        self._select_fps_unit_in_combo(camera_utils.get_maya_fps_unit())

    def _select_fps_unit_in_combo(self, unit_name: str):
        u = str(unit_name or "").strip()
        if not u:
            return
        self.fps_combo.blockSignals(True)
        idx = self.fps_combo.findData(u)
        if idx < 0:
            self.fps_combo.addItem(camera_utils.format_fps_unit_label(u), u)
            idx = self.fps_combo.findData(u)
        if idx >= 0:
            self.fps_combo.setCurrentIndex(idx)
        self.fps_combo.blockSignals(False)

    def _on_fps_changed(self, idx: int):
        unit = self.fps_combo.itemData(idx)
        label = self.fps_combo.itemText(idx)
        if unit and camera_utils.set_maya_fps_safe(unit):
            self._sync_timeline_range()
            self.state.last_status = f"Scene FPS set to {label} (keyframes kept at exact integer frames)."
            self.state.notify()

    def _on_sync_gate(self):
        cam = self.state.camera_transform
        _ok, msg = camera_utils.check_or_sync_camera_gate(cam, apply_sync=True)
        self.state.last_status = msg
        self._update_gate_indicator()
        self.state.notify()
        self._refresh_viewport()

    def _update_gate_indicator(self, force: bool = False):
        cam = self.state.camera_transform
        if not force and cam == getattr(self, "_gate_cache_cam", None):
            ok, msg = self._gate_cache_result
        else:
            ok, msg = camera_utils.check_or_sync_camera_gate(cam, apply_sync=False)
            self._gate_cache_cam = cam
            self._gate_cache_result = (ok, msg)
        if not ok:
            self.sync_gate_btn.setText("Sync Gate!")
            self.sync_gate_btn.setToolTip(msg + " — Click to match Camera Film Gate & Resolution.")
            self.sync_gate_btn.setStyleSheet("background-color: #b86b14; color: white; font-weight: bold;")
        else:
            self.sync_gate_btn.setText("Gate OK")
            self.sync_gate_btn.setToolTip(msg)
            self.sync_gate_btn.setStyleSheet("")

    def _ensure_pin_overlay(self):
        """Ensure VP2 geoTrackerOverlay exists when reopening saved scenes with pins."""
        if not self.state.pins:
            return
        try:
            if not cmds.ls(type="geoTrackerOverlay"):
                shape = cmds.createNode("geoTrackerOverlay", name="geoTrackerOverlayShape")
                parent = cmds.listRelatives(shape, parent=True, fullPath=True)
                if parent:
                    cmds.rename(parent[0], "geoTrackerOverlay")
        except Exception:
            pass

    def _on_scene_opened(self):
        if self.state.load_from_scene():
            self._ensure_pin_overlay()
        else:
            self.state.reset_scene_state()
            tracker.clear_analysis_cache()
            tracker.clear_mesh_cache()
        self._select_fps_unit_in_combo(camera_utils.get_maya_fps_unit())
        self._populate_cameras()
        self._sync_timeline_range()
        self._last_bs_ui_key = None
        self._refresh_ui()

    def _on_time_changed(self):
        self.state.active_pin_id = None
        self._refresh_ui()
        self._refresh_viewport()

    def _on_track_mode_changed(self, is_object_mode: bool):
        self.state.track_mode = "object" if is_object_mode else "camera"
        self.state.save_to_scene()
        mode_label = "Track Object (Move Mesh)" if is_object_mode else "Track Camera (Move Camera)"
        self.state.last_status = f"Mode switched to: {mode_label}"
        self.state.notify()

    def _populate_cameras(self):
        self.cam_combo.blockSignals(True)
        self.cam_combo.clear()
        cam_shapes = cmds.ls(type="camera") or []
        cam_xforms = []
        for shape in cam_shapes:
            parents = cmds.listRelatives(shape, parent=True) or []
            if parents:
                cam_xforms.append(parents[0])
        self.cam_combo.addItems(cam_xforms)

        if self.state.camera_transform in cam_xforms:
            self.cam_combo.setCurrentText(self.state.camera_transform)
        elif cam_xforms:
            default_cam = "persp" if "persp" in cam_xforms else cam_xforms[0]
            self.cam_combo.setCurrentText(default_cam)
            self.state.camera_transform = default_cam
        self.cam_combo.blockSignals(False)

    def _sync_timeline_range(self):
        start = int(round(cmds.playbackOptions(query=True, minTime=True)))
        end = int(round(cmds.playbackOptions(query=True, maxTime=True)))
        self.start_frame_spin.setValue(start)
        self.end_frame_spin.setValue(end)

    # ------------------------------------------------------------------
    # Mesh, Camera & Footage Handlers
    # ------------------------------------------------------------------

    def _on_pick_mesh(self):
        sel = cmds.ls(selection=True, objectsOnly=True) or []
        for node in sel:
            if cmds.nodeType(node) == "mesh":
                parents = cmds.listRelatives(node, parent=True) or []
                node = parents[0] if parents else node
            shapes = cmds.listRelatives(node, shapes=True, type="mesh") or []
            if shapes:
                self.state.mesh_transform = node
                self._sync_blendshape_from_mesh(node)
                self.state.save_to_scene()
                self.state.last_status = f"Target Mesh set to: {node}"
                self.state.notify()
                return
        self.state.last_status = "Please select a polygon mesh (or its faces) first."
        self.state.notify()

    def _on_pick_active_cam(self):
        self._populate_cameras()
        view = omui2.M3dView.active3dView()
        cam_dag = view.getCamera()
        cam_dag.pop()
        cam_name = cam_dag.partialPathName()
        if self.cam_combo.findText(cam_name) == -1:
            self.cam_combo.addItem(cam_name)
        self.cam_combo.setCurrentText(cam_name)
        self.state.camera_transform = cam_name
        self.state.save_to_scene()
        self.state.last_status = f"Camera set to active view: {cam_name}"
        self.state.notify()

    def _on_camera_changed(self, cam_name: str):
        if cam_name:
            self.state.camera_transform = cam_name
            self._update_gate_indicator()
            self._refresh_viewport()

    def _refresh_preset_combo(self, select_label: str = ""):
        cur = select_label or (self.preset_combo.currentText() if self.preset_combo.count() else "")
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItems(mesh_presets.get_preset_names())
        if cur:
            idx = self.preset_combo.findText(cur)
            if idx >= 0:
                self.preset_combo.setCurrentIndex(idx)
        self.preset_combo.blockSignals(False)

    def _on_add_custom_preset(self):
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Add Custom 3D Mesh Preset",
            "",
            "3D Meshes (*.obj *.fbx *.ma *.mb);;All Files (*.*)",
        )
        if not file_path:
            return
        ok, label, msg = mesh_presets.add_custom_preset_file(file_path)
        if ok:
            self._refresh_preset_combo(select_label=label)
        self.state.last_status = msg
        self.state.notify()

    def _on_create_preset(self):
        preset_name = self.preset_combo.currentText()
        cam = self.state.camera_transform
        if not cam or not cmds.objExists(cam):
            view = omui2.M3dView.active3dView()
            cam_dag = view.getCamera()
            cam_dag.pop()
            cam = cam_dag.partialPathName()
            self.state.camera_transform = cam

        mesh = mesh_presets.create_preset_mesh(preset_name, camera_transform=cam)
        self.state.clear_all_pins()
        self.state.mesh_transform = mesh
        self.state.blendshape_node = ""
        self.state.blendshape_targets = []
        self.state.identity_coeffs = []
        self.state.local_reshape_handles = []
        self._on_display_changed()
        self.state.last_status = f"Created preset '{preset_name}' -> {mesh} in front of {cam}."
        self.state.notify()
        self._refresh_viewport()

    def _on_center_geo(self):
        mesh = self.state.mesh_transform
        cam = self.state.camera_transform
        if not mesh or not cmds.objExists(mesh) or not cam or not cmds.objExists(cam):
            self.state.last_status = "Select a valid Target Mesh and Camera first."
            self.state.notify()
            return
        self.state.push_undo()
        if camera_utils.center_geo_to_camera(mesh, cam):
            self.state.last_status = f"Centered '{mesh}' in front of '{cam}'."
            self.state.notify()
            self._refresh_viewport()

    def _on_auto_align_face(self):
        _ok, msg = face_align.auto_align_face_at_current_frame()
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    # --- Texture Builder & Export handlers (v0.7) ---
    def _on_bake_texture(self):
        out_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Baked UV Texture",
            "geoTrack_baked_texture.png",
            "PNG Image (*.png);;JPEG Image (*.jpg);;TIFF Image (*.tif)",
        )
        if not out_path:
            return

        if self.tex_frames_combo.currentIndex() == 1:
            frames = self.state.get_pinned_frames() or [self.state.current_frame()]
        else:
            frames = [self.state.current_frame()]

        res_map = {0: 1024, 1: 2048, 2: 4096}
        tex_size = res_map.get(self.tex_res_combo.currentIndex(), 2048)

        self.track_progress.setVisible(True)
        self.track_progress.setValue(0)

        def on_prog(idx: int, total: int, msg: str):
            pct = int(round(100.0 * idx / max(1, total)))
            self.track_progress.setValue(pct)
            self.status_label.setText(msg)
            QtWidgets.QApplication.processEvents()

        try:
            ok, msg = texture_builder.bake_texture_from_frames(
                out_path, frames, tex_size=tex_size, progress_cb=on_prog
            )
        except Exception as exc:
            ok, msg = False, f"Texture bake error: {exc}"
        finally:
            self.track_progress.setVisible(False)
        if ok and self.tex_assign_rs_cb.isChecked():
            ok_m, msg_m = texture_builder.assign_redshift_texture_material(
                self.state.mesh_transform, out_path
            )
            if ok_m:
                msg = f"{msg} | {msg_m}"

        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_export_alembic(self):
        out_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Alembic (.abc)", "geoTrack_export.abc", "Alembic (*.abc)"
        )
        if not out_path:
            return
        _ok, msg = exporter.export_alembic(
            out_path, self.start_frame_spin.value(), self.end_frame_spin.value()
        )
        self.state.last_status = msg
        self.state.notify()

    def _on_export_fbx(self):
        out_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export FBX (.fbx)", "geoTrack_export.fbx", "FBX (*.fbx)"
        )
        if not out_path:
            return
        _ok, msg = exporter.export_fbx(
            out_path, self.start_frame_spin.value(), self.end_frame_spin.value()
        )
        self.state.last_status = msg
        self.state.notify()

    def _on_export_nuke_chan(self):
        out_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Nuke (.chan)", "geoTrack_camera.chan", "Nuke Chan (*.chan);;Text (*.txt)"
        )
        if not out_path:
            return
        _ok, msg = exporter.export_nuke_chan(
            out_path, self.start_frame_spin.value(), self.end_frame_spin.value()
        )
        self.state.last_status = msg
        self.state.notify()

    def _on_export_after_effects(self):
        out_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export After Effects (.ma)", "geoTrack_for_AE.ma", "Maya ASCII (*.ma)"
        )
        if not out_path:
            return
        scale_val = float(self.ae_scale_combo.currentData() or self.state.ae_export_scale or 1.0)
        _ok, msg = exporter.export_after_effects_ma(
            out_path,
            self.start_frame_spin.value(),
            self.end_frame_spin.value(),
            world_scale=scale_val,
        )
        self.state.last_status = msg
        self.state.notify()

    def _on_ae_scale_changed(self, idx: int):
        val = float(self.ae_scale_combo.itemData(idx) or 1.0)
        self.state.ae_export_scale = val
        self.state.save_to_scene()
        self.state.last_status = f"After Effects World Scale set to x{val:g}."
        self.status_label.setText(self.state.last_status)

    def _on_create_pin_locators(self, bake_world: bool):
        _ok, msg = exporter.create_locators_from_pins(
            bake_world_space=bake_world,
            start_frame=self.start_frame_spin.value(),
            end_frame=self.end_frame_spin.value(),
        )
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_jump_worst_frame(self):
        worst = self.state.get_worst_tracked_frame()
        if worst is None:
            self.state.last_status = "No tracked frame confidence data yet. Run Track Fwd / Track Back first."
            self.state.notify()
            return
        f_num, inl, tot = worst
        cmds.currentTime(f_num, edit=True)
        self.state.last_status = (
            f"Jumped to weakest tracked frame F{f_num} ({inl}/{tot} inliers) — adjust a Pin here then Refine!"
        )
        self.state.notify()
        self._refresh_viewport()

    def _on_load_image_plane(self):
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Video (.mp4/.mov) or Image Sequence Frame",
            "",
            "Footage (*.mp4 *.mov *.avi *.mkv *.png *.jpg *.jpeg *.tif *.tiff *.exr *.tga);;All Files (*.*)",
        )
        if not file_path:
            return

        is_vid = camera_utils.is_video_file(file_path)
        if is_vid:
            self.track_progress.setVisible(True)
            self.track_progress.setValue(0)

        def on_extract_progress(idx: int, total: int, msg: str):
            pct = int(round(100.0 * idx / max(1, total)))
            self.track_progress.setValue(pct)
            self.status_label.setText(msg)
            QtWidgets.QApplication.processEvents()

        selected_fps_unit = self.fps_combo.currentData() or camera_utils.DEFAULT_FPS_UNIT
        try:
            cam_xform, min_f, max_f, img_w, img_h = camera_utils.create_camera_from_footage(
                file_path,
                progress_cb=on_extract_progress if is_vid else None,
                sequence_fps_unit=selected_fps_unit,
            )
        except Exception as exc:
            self.track_progress.setVisible(False)
            self.state.last_status = f"Failed to load footage: {exc}"
            self.state.notify()
            return
        finally:
            if is_vid:
                self.track_progress.setVisible(False)

        self._select_fps_unit_in_combo(camera_utils.get_maya_fps_unit())
        self.state.camera_transform = cam_xform
        self.state.save_to_scene()
        self._populate_cameras()
        self.cam_combo.setCurrentText(cam_xform)
        self.start_frame_spin.setValue(min_f)
        self.end_frame_spin.setValue(max_f)
        self._update_gate_indicator()
        self.state.last_status = (
            f"Created camera '{cam_xform}' ({img_w}x{img_h}, {self.fps_combo.currentText()}, frames {min_f}..{max_f})."
        )
        self.state.notify()
        self._refresh_viewport()

    # ------------------------------------------------------------------
    # Display Handlers
    # ------------------------------------------------------------------

    def _on_wire_bright_changed(self, val: int):
        self.wire_bright_val.setText(f"{val}%")
        self._on_display_changed()

    def _on_display_changed(self, *_args):
        mesh = self.state.mesh_transform
        if not mesh or not cmds.objExists(mesh):
            return
        preset_name = self.wire_color_combo.currentText()
        rgb = display_utils.WIRE_COLOR_PRESETS.get(preset_name, (0.25, 0.85, 0.95))
        brightness = self.wire_bright_slider.value() / 100.0
        hidden_line = self.hidden_line_cb.isChecked()
        ok = display_utils.apply_tracking_display(
            mesh,
            cull_backfaces=self.cull_backface_cb.isChecked(),
            color_rgb=rgb,
            brightness=brightness,
            hidden_line=hidden_line,
            camera_transform=self.state.camera_transform,
        )
        if ok:
            mode_tag = "Hidden-Line" if hidden_line else "front-only"
            self.state.last_status = (
                f"Applied {mode_tag} wireframe ({preset_name}, {self.wire_bright_slider.value()}%)."
            )
            self.status_label.setText(self.state.last_status)
            self._refresh_viewport()

    def _on_restore_display(self):
        mesh = self.state.mesh_transform
        if mesh and display_utils.restore_original_display(mesh, camera_transform=self.state.camera_transform):
            self.hidden_line_cb.blockSignals(True)
            self.hidden_line_cb.setChecked(False)
            self.hidden_line_cb.blockSignals(False)
            self.state.last_status = f"Restored original wireframe display for {mesh}."
            self.state.notify()
            self._refresh_viewport()

    # ------------------------------------------------------------------
    # Pinning, Undo/Redo, Masks, Optics & Tracking Handlers
    # ------------------------------------------------------------------

    def _on_toggle_tool(self, checked: bool):
        if checked:
            if not cmds.contextInfo(_CTX_INSTANCE_NAME, exists=True):
                cmds.geoTrackerPinContext(_CTX_INSTANCE_NAME)
            cmds.setToolTo(_CTX_INSTANCE_NAME)
        else:
            cmds.setToolTo("selectSuperContext")

    def _on_undo(self):
        if self.state.undo():
            self._refresh_viewport()

    def _on_redo(self):
        if self.state.redo():
            self._refresh_viewport()

    def _jump_pin_frame(self, direction: int):
        pinned = self.state.get_pinned_frames()
        if not pinned:
            self.state.last_status = "No pinned keyframes yet."
            self.state.notify()
            return
        cur = self.state.current_frame()
        if direction > 0:
            cands = [f for f in pinned if f > cur]
            target = cands[0] if cands else pinned[0]
        else:
            cands = [f for f in pinned if f < cur]
            target = cands[-1] if cands else pinned[-1]
        cmds.currentTime(target, edit=True)

    def _on_delete_pin_key(self):
        cur_f = self.state.current_frame()
        self.state.clear_frame_targets(cur_f, delete_maya_key=True)
        self.state.last_status = f"Deleted Pin Keyframe & Maya key at frame {cur_f}."
        self.state.notify()
        self._refresh_viewport()

    def _on_solve_now(self):
        ok, _err = pnp_solver.solve_current_state(keyframe=self.state.auto_keyframe)
        if not ok:
            self.state.last_status = "Need Target Mesh, Camera, and at least 1 Pin on this frame."
            self.state.notify()
        self._refresh_viewport()

    def _on_keyframe_mesh(self):
        target = self.state.active_target_node()
        if not target or not cmds.objExists(target):
            self.state.last_status = "No valid target node to keyframe."
            self.state.notify()
            return
        cmds.setKeyframe(target, attribute=list(AXIS_NAMES))
        frame = self.state.current_frame()
        self.state.last_status = f"Keyframed {target} (T/R) at frame {frame}."
        self.state.notify()

    def _on_clear_frame_pins(self):
        self.state.clear_frame_targets()
        self.state.last_status = f"Unpinned frame {self.state.current_frame()} (3D pins kept on mesh)."
        self.state.notify()
        self._refresh_viewport()

    def _on_clear_all_pins(self):
        self.state.clear_all_pins()
        self.state.last_status = "Cleared pins across all frames."
        self.state.notify()
        self._refresh_viewport()

    def _delete_pin(self, pin_id: int):
        self.state.remove_pin(pin_id)
        if self.state.auto_solve and self.state.pins:
            pnp_solver.solve_current_state()
        self._refresh_viewport()

    def _on_lock_axis_toggled(self, axis: str, checked: bool):
        self.state.locked_axes[axis] = bool(checked)
        self.state.save_to_scene()
        locked = [a.upper() for a, v in self.state.locked_axes.items() if v]
        self.state.last_status = f"Locked axes: {', '.join(locked) if locked else 'None'}"
        self.status_label.setText(self.state.last_status)

    def _on_unlock_all_axes(self):
        for a in AXIS_NAMES:
            self.state.locked_axes[a] = False
        self.state.save_to_scene()
        self.state.last_status = "Unlocked all transform axes."
        self.state.notify()

    def _on_exclude_selected_faces(self):
        sel = cmds.ls(selection=True, flatten=True) or []
        face_items = [item for item in sel if ".f[" in item]
        if not face_items:
            self.state.last_status = "Select polygon faces (F11) on the target mesh first."
            self.state.notify()
            return

        mesh = self.state.mesh_transform
        if not mesh or not cmds.objExists(mesh):
            first_node = face_items[0].split(".f[")[0]
            if cmds.nodeType(first_node) == "mesh":
                parents = cmds.listRelatives(first_node, parent=True) or []
                first_node = parents[0] if parents else first_node
            if cmds.objExists(first_node):
                self.state.mesh_transform = first_node
                mesh = first_node

        face_ids = set(self.state.excluded_faces)
        added = 0
        for item in face_items:
            node_part = item.split(".f[")[0]
            parent_part = (cmds.listRelatives(node_part, parent=True) or [None])[0] if cmds.objExists(node_part) else None
            if node_part == mesh or parent_part == mesh:
                try:
                    fid = int(item.split(".f[")[1].rstrip("]"))
                    if fid not in face_ids:
                        face_ids.add(fid)
                        added += 1
                except ValueError:
                    pass

        self.state.excluded_faces = sorted(face_ids)
        self.state.save_to_scene()
        self.state.last_status = (
            f"Surface Mask ({mesh}): excluded +{added} face(s) (total {len(self.state.excluded_faces)})."
        )
        self.state.notify()

    def _on_select_excluded_faces(self):
        mesh = self.state.mesh_transform
        if not mesh or not cmds.objExists(mesh) or not self.state.excluded_faces:
            self.state.last_status = "No excluded faces to select."
            self.state.notify()
            return
        comps = [f"{mesh}.f[{fid}]" for fid in self.state.excluded_faces]
        cmds.select(comps, replace=True)
        self.state.last_status = f"Selected {len(comps)} excluded face(s) on {mesh}."
        self.state.notify()

    def _on_clear_excluded_faces(self):
        self.state.excluded_faces = []
        self.state.save_to_scene()
        self.state.last_status = "Cleared Surface Mask (all faces active)."
        self.state.notify()

    def _on_paint_mask_2d(self):
        if self._mask_painter_dlg is not None:
            try:
                self._mask_painter_dlg.close()
                self._mask_painter_dlg.deleteLater()
            except Exception:
                pass
        self._mask_painter_dlg = mask_painter.show_mask_painter(parent=self)

    def _on_seq_mask_2d_toggled(self, checked: bool):
        self.state.mask_2d_sequence_mode = bool(checked)
        self.state.save_to_scene()
        self.state.last_status = "2D Mask Sequence Mode: " + ("ON (per-frame)" if checked else "OFF (static fallback)")
        self.status_label.setText(self.state.last_status)

    def _on_load_mask_2d(self):
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select 2D Occlusion Mask Image or Sequence",
            "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.exr *.tga);;All Files (*.*)",
        )
        if not file_path:
            return
        is_seq, _f0, _f1 = camera_utils.detect_image_sequence_range(file_path)
        self.state.mask_2d_path = file_path
        self.state.mask_2d_sequence_mode = bool(is_seq)
        self.state.save_to_scene()
        seq_note = " (Sequence)" if is_seq else ""
        self.state.last_status = f"Loaded 2D Mask{seq_note}: {os.path.basename(file_path)}"
        self.state.notify()

    def _on_invert_mask_2d(self, checked: bool):
        self.state.mask_2d_invert = bool(checked)
        self.state.save_to_scene()

    def _on_clear_mask_2d(self):
        self.state.mask_2d_path = ""
        self.state.mask_2d_sequence_mode = False
        self.state.save_to_scene()
        self.state.last_status = "Cleared 2D Occlusion Mask."
        self.state.notify()

    def _on_add_occ_3d(self):
        sel = cmds.ls(selection=True, transforms=True) or []
        added = 0
        for node in sel:
            if node == self.state.mesh_transform:
                continue
            shapes = cmds.listRelatives(node, shapes=True, type="mesh") or []
            if shapes and node not in self.state.occlusion_meshes:
                self.state.occlusion_meshes.append(node)
                added += 1
        self.state.save_to_scene()
        if added:
            self.state.last_status = f"Added {added} 3D Blocker mesh(es): {', '.join(self.state.occlusion_meshes)}"
        else:
            self.state.last_status = "Select a polygon mesh (other than Target Mesh) to add as 3D Blocker."
        self.state.notify()

    def _on_clear_occ_3d(self):
        self.state.occlusion_meshes = []
        self.state.save_to_scene()
        self.state.last_status = "Cleared 3D Occlusion Blockers."
        self.state.notify()

    def _on_track_engine_changed(self, idx: int):
        eng = str(self.track_engine_combo.itemData(idx) or "hybrid_xfeat")
        self.state.track_engine = eng
        self.state.save_to_scene()
        note = ""
        if eng in ("hybrid_xfeat", "hybrid_full"):
            ok_xf, xf_msg = rigid_tracker.is_xfeat_available()
            note = f" ({xf_msg})" if not ok_xf else " (XFeat ONNX Ready)"
        self.state.last_status = f"Track Engine set to: {self.track_engine_combo.itemText(idx)}{note}."
        self.state.notify()

    def _on_track_res_changed(self, idx: int):
        max_dim = int(self.track_res_combo.itemData(idx) or 0)
        self.state.track_proxy_max_dim = max_dim
        tracker.clear_analysis_cache()
        self.state.save_to_scene()
        self.state.last_status = f"Track Resolution set to: {self.track_res_combo.itemText(idx)}."
        self.state.notify()

    def _on_plate_enhance_changed(self, idx: int):
        mode = str(self.plate_enhance_combo.itemData(idx) or "standard")
        self.state.track_plate_enhance = mode
        tracker.clear_analysis_cache()
        self.state.save_to_scene()
        self.state.last_status = f"Plate Enhance set to: {self.plate_enhance_combo.itemText(idx)}."
        self.state.notify()

    def _on_track_zoom_toggled(self, checked: bool):
        self.state.track_focal_length = bool(checked)
        self.state.save_to_scene()
        self.state.last_status = "Variable Focal Length (Zoom Tracking) " + ("ENABLED." if checked else "disabled.")
        self.status_label.setText(self.state.last_status)

    def _on_lens_preset_changed(self, idx: int):
        if idx < 0 or idx >= len(LENS_PRESETS):
            return
        name, k1, k2 = LENS_PRESETS[idx]
        if k1 is None or k2 is None:
            return
        self.state.lens_k1 = float(k1)
        self.state.lens_k2 = float(k2)
        self.state.save_to_scene()
        self.state.last_status = f"Lens Preset '{name}' applied (k1={k1}, k2={k2})."
        self.state.notify()

    def _on_lens_changed(self, *_args):
        self.state.lens_k1 = float(self.k1_spin.value())
        self.state.lens_k2 = float(self.k2_spin.value())
        self.state.save_to_scene()
        self._sync_lens_preset_combo()

    def _sync_lens_preset_combo(self):
        self.lens_preset_combo.blockSignals(True)
        matched_idx = len(LENS_PRESETS) - 1  # Custom
        for idx, (_name, k1, k2) in enumerate(LENS_PRESETS):
            if k1 is not None and abs(self.state.lens_k1 - k1) < 1e-4 and abs(self.state.lens_k2 - k2) < 1e-4:
                matched_idx = idx
                break
        self.lens_preset_combo.setCurrentIndex(matched_idx)
        self.lens_preset_combo.blockSignals(False)

    def _on_estimate_lens(self):
        self.state.push_undo()
        _ok, _k1, _k2, msg = pnp_solver.estimate_lens_distortion_from_current_pins()
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_reset_lens(self):
        self.state.lens_k1 = 0.0
        self.state.lens_k2 = 0.0
        self.state.save_to_scene()
        self.state.last_status = "Reset Lens Distortion to 0.0 (No Distortion)."
        self.state.notify()

    def _on_analyze_shot(self):
        self.track_progress.setVisible(True)
        self.track_progress.setValue(0)
        self.stop_track_btn.setEnabled(True)

        def on_progress(idx: int, total: int, msg: str):
            pct = int(round(100.0 * idx / max(1, total)))
            self.track_progress.setValue(pct)
            self.status_label.setText(msg)
            QtWidgets.QApplication.processEvents()

        _ok, msg = tracker.analyze_range(
            self.start_frame_spin.value(),
            self.end_frame_spin.value(),
            progress_cb=on_progress,
        )
        self.stop_track_btn.setEnabled(False)
        self.track_progress.setVisible(False)
        self.state.last_status = msg
        self.state.notify()

    def _on_clear_cache(self):
        tracker.clear_analysis_cache()
        self.state.last_status = "Cleared Optical Flow analysis cache."
        self.state.notify()

    def _run_tracking(self, start_f: int, end_f: int):
        self.track_progress.setVisible(True)
        self.track_progress.setValue(0)
        self.stop_track_btn.setEnabled(True)

        def on_progress(step_idx: int, total: int, msg: str):
            pct = int(round(100.0 * step_idx / max(1, total)))
            self.track_progress.setValue(pct)
            self.status_label.setText(msg)
            QtWidgets.QApplication.processEvents()

        _ok, msg = tracker.track_range(start_f, end_f, progress_cb=on_progress)
        self.stop_track_btn.setEnabled(False)
        self.track_progress.setVisible(False)
        self.state.last_status = msg
        self.state.notify()

    def _on_track_forward(self):
        cur = self.state.current_frame()
        end = self.end_frame_spin.value()
        if end <= cur:
            self.state.last_status = f"End frame ({end}) must be > current frame ({cur})."
            self.state.notify()
            return
        self._run_tracking(cur, end)

    def _on_track_backward(self):
        cur = self.state.current_frame()
        start = self.start_frame_spin.value()
        if start >= cur:
            self.state.last_status = f"Start frame ({start}) must be < current frame ({cur})."
            self.state.notify()
            return
        self._run_tracking(cur, start)

    def _on_track_step(self, delta: int):
        cur = self.state.current_frame()
        self._run_tracking(cur, cur + delta)

    def _on_stop_tracking(self):
        self.state.cancel_tracking = True

    def _on_refine_between_pins(self):
        self.track_progress.setVisible(True)
        self.track_progress.setValue(0)
        self.stop_track_btn.setEnabled(True)

        def on_progress(step_idx: int, total: int, msg: str):
            pct = int(round(100.0 * step_idx / max(1, total)))
            self.track_progress.setValue(pct)
            self.status_label.setText(msg)
            QtWidgets.QApplication.processEvents()

        _ok, msg = tracker.refine_between_pin_keyframes(progress_cb=on_progress)
        self.stop_track_btn.setEnabled(False)
        self.track_progress.setVisible(False)
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_smooth_track(self):
        _ok, msg = tracker.smooth_mesh_animation(
            self.state.active_target_node(),
            self.start_frame_spin.value(),
            self.end_frame_spin.value(),
            window=self.smooth_win_spin.value(),
            preserve_pinned_frames=True,
        )
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    # ------------------------------------------------------------------
    # Refresh & Window Lifecycle
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Deformable BlendShape FaceTrack Handlers (v0.9)
    # ------------------------------------------------------------------

    def _on_auto_reshape_current(self):
        rig = float(self.reshape_rigidity_combo.currentData() or self.state.reshape_rigidity or 3.5)
        _ok, _err, msg = face_reshape.auto_reshape_from_footage(
            frames=[self.state.current_frame()],
            rigidity=rig,
            keyframe=self.state.auto_keyframe,
            fit_expressions=getattr(self.state, "reshape_fit_expressions", False),
            lock_symmetry=getattr(self.state, "reshape_lock_symmetry", True),
            estimate_focal=getattr(self.state, "reshape_estimate_focal", False),
        )
        self._last_bs_ui_key = None
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_auto_reshape_multi(self):
        f0 = int(self.start_frame_spin.value())
        f1 = int(self.end_frame_spin.value())
        lo, hi = min(f0, f1), max(f0, f1)
        if hi - lo <= 4:
            sample_frames = list(range(lo, hi + 1))
        else:
            step = float(hi - lo) / 4.0
            sample_frames = sorted({int(round(lo + i * step)) for i in range(5)})
            cur_f = self.state.current_frame()
            if lo <= cur_f <= hi and cur_f not in sample_frames:
                sample_frames.append(cur_f)
                sample_frames.sort()

        rig = float(self.reshape_rigidity_combo.currentData() or self.state.reshape_rigidity or 3.5)
        self.track_progress.setVisible(True)
        self.track_progress.setValue(0)

        def on_prog(idx: int, total: int, msg: str):
            pct = int(round(100.0 * idx / max(1, total)))
            self.track_progress.setValue(pct)
            self.status_label.setText(msg)
            QtWidgets.QApplication.processEvents()

        try:
            _ok, _err, msg = face_reshape.auto_reshape_from_footage(
                frames=sample_frames,
                rigidity=rig,
                keyframe=self.state.auto_keyframe,
                fit_expressions=getattr(self.state, "reshape_fit_expressions", False),
                lock_symmetry=getattr(self.state, "reshape_lock_symmetry", True),
                estimate_focal=getattr(self.state, "reshape_estimate_focal", False),
                progress_cb=on_prog,
            )
        finally:
            self.track_progress.setVisible(False)
        self._last_bs_ui_key = None
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_live_reshape_toggled(self, checked: bool):
        self.state.live_reshape_face = bool(checked)
        self.state.save_to_scene()
        self.state.last_status = "Live Reshape on Pin Drag " + ("ENABLED." if checked else "disabled.")
        self.status_label.setText(self.state.last_status)

    def _on_reshape_sym_toggled(self, checked: bool):
        self.state.reshape_lock_symmetry = bool(checked)
        self.state.save_to_scene()
        self.state.last_status = "Lock Symmetry during Reshape " + ("ENABLED." if checked else "disabled.")
        self.status_label.setText(self.state.last_status)

    def _on_reshape_focal_toggled(self, checked: bool):
        self.state.reshape_estimate_focal = bool(checked)
        self.state.save_to_scene()
        self.state.last_status = "Estimate Focal during Reshape " + ("ENABLED." if checked else "disabled.")
        self.status_label.setText(self.state.last_status)

    def _on_fit_expr_reshape_toggled(self, checked: bool):
        self.state.reshape_fit_expressions = bool(checked)
        self.state.save_to_scene()
        self.state.last_status = "Fit Expressions during Reshape " + ("ENABLED." if checked else "disabled.")
        self.status_label.setText(self.state.last_status)

    def _on_reshape_rigidity_changed(self, idx: int):
        rig = float(self.reshape_rigidity_combo.itemData(idx) or 3.5)
        self.state.reshape_rigidity = rig
        self.state.save_to_scene()

    def _on_reshape_face(self):
        rig = float(self.reshape_rigidity_combo.currentData() or self.state.reshape_rigidity or 3.5)
        _ok, _err, msg = face_reshape.solve_reshape_from_pins(
            multi_frame=True,
            rigidity=rig,
            keyframe=self.state.auto_keyframe,
            fit_expressions=getattr(self.state, "reshape_fit_expressions", False),
            lock_symmetry=getattr(self.state, "reshape_lock_symmetry", True),
            estimate_focal=getattr(self.state, "reshape_estimate_focal", False),
        )
        self._last_bs_ui_key = None
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_reset_face_shape(self):
        _ok, msg = face_reshape.reset_face_shape(self.state.mesh_transform)
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _sync_blendshape_from_mesh(self, mesh_transform: str) -> None:
        nodes = face_tracker.find_blendshape_nodes(mesh_transform)
        if nodes:
            bs = nodes[0]
            targets = face_tracker.get_blendshape_targets(bs)
            self.state.blendshape_node = bs
            if not self.state.blendshape_targets:
                self.state.blendshape_targets = list(targets)
        else:
            self.state.blendshape_node = ""
            self.state.blendshape_targets = []

    def _on_detect_blendshapes(self):
        mesh = self.state.mesh_transform
        if not mesh or not cmds.objExists(mesh):
            self.state.last_status = "Select a Target Mesh first."
            self.state.notify()
            return
        nodes = face_tracker.find_blendshape_nodes(mesh)
        if not nodes:
            self.state.blendshape_node = ""
            self.state.blendshape_targets = []
            self.state.last_status = f"No BlendShape deformer found on '{mesh}'. Click 'Create Auto Face BlendShapes'."
        else:
            bs = nodes[0]
            targets = face_tracker.get_blendshape_targets(bs)
            self.state.blendshape_node = bs
            self.state.blendshape_targets = list(targets)
            self.state.save_to_scene()
            self.state.last_status = f"Detected BlendShape '{bs}' ({len(targets)} targets)."
        self._last_bs_ui_key = None
        self.state.notify()

    def _on_apply_face_mask_preset(self, preset_key: str):
        replace = (preset_key == "rigid_face")
        _ok, msg, _cnt = face_tracker.apply_face_mask_preset(
            self.state.mesh_transform, preset_key, replace=replace
        )
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_create_auto_blendshapes(self):
        ok, msg, _targets = face_tracker.create_auto_face_blendshapes(self.state.mesh_transform)
        self._last_bs_ui_key = None
        self.state.last_status = msg
        self.state.notify()
        if ok:
            self._refresh_viewport()

    def _on_rebuild_auto_blendshapes(self):
        ok, msg, _targets = face_tracker.create_auto_face_blendshapes(
            self.state.mesh_transform, replace_existing=True
        )
        self._last_bs_ui_key = None
        self.state.last_status = msg
        self.state.notify()
        if ok:
            self._refresh_viewport()

    def _on_face_sym_toggled(self, checked: bool):
        self.state.face_symmetry_coupling = bool(checked)
        self.state.save_to_scene()
        self.state.last_status = "Symmetry Coupling (3/4 View) " + ("ENABLED." if checked else "disabled.")
        self.status_label.setText(self.state.last_status)

    def _on_face_refine_rigid_toggled(self, checked: bool):
        self.state.face_refine_rigid = bool(checked)
        self.state.save_to_scene()
        self.state.last_status = "Joint Micro-Pose Refine " + ("ENABLED." if checked else "disabled.")
        self.status_label.setText(self.state.last_status)

    def _selected_bs_targets(self) -> List[str]:
        selected = []
        for i in range(self.bs_targets_list.count()):
            item = self.bs_targets_list.item(i)
            if item.checkState() == QtCore.Qt.Checked:
                selected.append(item.text())
        return selected

    def _on_bs_target_item_changed(self, _item):
        self.state.blendshape_targets = self._selected_bs_targets()
        self.state.save_to_scene()
        self.bs_count_lbl.setText(f"{len(self.state.blendshape_targets)} active")

    def _set_all_bs_targets(self, checked: bool):
        st = QtCore.Qt.Checked if checked else QtCore.Qt.Unchecked
        self.bs_targets_list.blockSignals(True)
        for i in range(self.bs_targets_list.count()):
            self.bs_targets_list.item(i).setCheckState(st)
        self.bs_targets_list.blockSignals(False)
        self.state.blendshape_targets = self._selected_bs_targets()
        self.state.save_to_scene()
        self.bs_count_lbl.setText(f"{len(self.state.blendshape_targets)} active")

    def _on_face_neutral_changed(self, val: int):
        self.state.face_neutral_frame = int(val)
        self.state.save_to_scene()

    def _on_set_neutral_current(self):
        cur_f = self.state.current_frame()
        self.face_neutral_spin.setValue(cur_f)
        self.state.face_neutral_frame = cur_f
        self.state.save_to_scene()
        self.state.last_status = f"Set FaceTrack Neutral Reference Frame to F{cur_f}."
        self.state.notify()

    def _on_track_expressions(self):
        self._run_face_tracking(include_rigid=False)

    def _on_track_rigid_and_expressions(self):
        self._run_face_tracking(include_rigid=True)

    def _run_face_tracking(self, include_rigid: bool):
        start_f = self.start_frame_spin.value()
        end_f = self.end_frame_spin.value()
        if end_f == start_f:
            self.state.last_status = "Set a multi-frame Start/End range first."
            self.state.notify()
            return

        idx = self.face_damping_combo.currentIndex()
        _lbl, sm_w, nu_w = FACE_DAMPING_OPTIONS[idx] if 0 <= idx < len(FACE_DAMPING_OPTIONS) else FACE_DAMPING_OPTIONS[1]
        targets = self._selected_bs_targets() or list(self.state.blendshape_targets)

        self.track_progress.setVisible(True)
        self.track_progress.setValue(0)
        self.stop_track_btn.setEnabled(True)

        def on_progress(step_idx: int, total: int, msg: str):
            pct = int(round(100.0 * step_idx / max(1, total)))
            self.track_progress.setValue(pct)
            self.status_label.setText(msg)
            QtWidgets.QApplication.processEvents()

        sym_cpl = bool(getattr(self.state, "face_symmetry_coupling", True))
        if include_rigid and face_reshape.is_reshapable_mesh(self.state.mesh_transform):
            _ok, msg = face_tracker.track_face_joint_range(
                start_f,
                end_f,
                target_names=targets,
                smoothness=sm_w,
                neutral_reg=nu_w,
                symmetry_coupling=sym_cpl,
                progress_cb=on_progress,
            )
        else:
            if include_rigid:
                ok_r, msg_r = tracker.track_range(start_f, end_f, progress_cb=on_progress)
                if not ok_r or self.state.cancel_tracking:
                    self.stop_track_btn.setEnabled(False)
                    self.track_progress.setVisible(False)
                    self.state.last_status = msg_r
                    self.state.notify()
                    return

            self.track_progress.setVisible(True)
            self.stop_track_btn.setEnabled(True)
            ref_rig = bool(getattr(self.state, "face_refine_rigid", False) or include_rigid)
            _ok, msg = face_tracker.track_blendshapes_range(
                start_f,
                end_f,
                target_names=targets,
                smoothness=sm_w,
                neutral_reg=nu_w,
                symmetry_coupling=sym_cpl,
                refine_rigid=ref_rig,
                progress_cb=on_progress,
            )
        self.stop_track_btn.setEnabled(False)
        self.track_progress.setVisible(False)
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_smooth_expressions(self):
        targets = self._selected_bs_targets() or list(self.state.blendshape_targets)
        _ok, msg = face_tracker.smooth_blendshapes(
            self.state.blendshape_node,
            targets,
            self.start_frame_spin.value(),
            self.end_frame_spin.value(),
            window=self.smooth_win_spin.value(),
        )
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_reset_expressions(self):
        targets = self._selected_bs_targets() or list(self.state.blendshape_targets)
        _ok, msg = face_tracker.reset_blendshapes(self.state.blendshape_node, targets, delete_keys=True)
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    # ------------------------------------------------------------------
    # Mesh Warp (Tab 5) Handlers
    # ------------------------------------------------------------------

    def _on_mw_paint_brush(self):
        _ok, msg = mesh_warp.launch_paint_brush(self.state.mesh_transform, load_existing=True)
        self.state.last_status = msg
        self.state.notify()

    def _on_mw_add_selection(self):
        ok, msg, _cnt = mesh_warp.capture_soft_selection_weights(
            self.state.mesh_transform, feather_rings=3, mode="add"
        )
        if ok and self.mw_preview_btn.isChecked():
            mesh_warp.toggle_weight_preview(self.state.mesh_transform, True)
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_mw_erase_selection(self):
        ok, msg, _cnt = mesh_warp.capture_soft_selection_weights(
            self.state.mesh_transform, feather_rings=0, mode="subtract"
        )
        if ok and self.mw_preview_btn.isChecked():
            mesh_warp.toggle_weight_preview(self.state.mesh_transform, True)
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_mw_capture_selection(self):
        ok, msg, _cnt = mesh_warp.capture_soft_selection_weights(
            self.state.mesh_transform, feather_rings=3, mode="replace"
        )
        if ok and self.mw_preview_btn.isChecked():
            mesh_warp.toggle_weight_preview(self.state.mesh_transform, True)
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_mw_auto_face_skin(self):
        ok, msg, _cnt = mesh_warp.build_auto_face_skin_weights(self.state.mesh_transform)
        if ok and self.mw_preview_btn.isChecked():
            mesh_warp.toggle_weight_preview(self.state.mesh_transform, True)
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_mw_smooth_weights(self):
        ok, msg, _cnt = mesh_warp.smooth_warp_weights(self.state.mesh_transform, iterations=2)
        if ok and self.mw_preview_btn.isChecked():
            mesh_warp.toggle_weight_preview(self.state.mesh_transform, True)
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_mw_preview_weights(self, checked: bool):
        _ok, msg = mesh_warp.toggle_weight_preview(self.state.mesh_transform, checked)
        self.state.last_status = msg
        self.status_label.setText(msg)
        self._refresh_viewport()

    def _on_mw_clear_weights(self):
        self.state.mesh_warp_weights = {}
        self.state.save_to_scene()
        if self.mw_preview_btn.isChecked():
            self.mw_preview_btn.blockSignals(True)
            self.mw_preview_btn.setChecked(False)
            self.mw_preview_btn.blockSignals(False)
            mesh_warp.toggle_weight_preview(self.state.mesh_transform, False)
        self.state.last_status = "Cleared Surface Mesh Warp vertex weights."
        self.state.notify()
        self._refresh_viewport()

    def _on_mw_ref_changed(self, val: int):
        self.state.mesh_warp_ref_frame = int(val)
        self.state.save_to_scene()

    def _on_mw_set_ref_current(self):
        cur_f = self.state.current_frame()
        self.mw_ref_spin.setValue(cur_f)
        self.state.mesh_warp_ref_frame = cur_f
        self.state.save_to_scene()
        self.state.last_status = f"Set Surface Mesh Warp Reference Frame to F{cur_f}."
        self.state.notify()

    def _on_mw_stiffness_changed(self, idx: int):
        key = str(self.mw_stiff_combo.itemData(idx) or "absolute_lock")
        self.state.mesh_warp_stiffness = key
        self.state.save_to_scene()

    def _on_mw_ref_anchor_toggled(self, checked: bool):
        self.state.mesh_warp_ref_anchor = bool(checked)
        self.state.save_to_scene()

    def _on_mw_photo_toggled(self, checked: bool):
        self.state.mesh_warp_use_photometric = bool(checked)
        self.state.save_to_scene()

    def _on_mw_bake_mode_changed(self, idx: int):
        key = str(self.mw_bake_combo.itemData(idx) or "adaptive_svd")
        self.state.mesh_warp_bake_mode = key
        self.state.save_to_scene()

    def _on_mw_sculpt_brush(self, mode: str):
        _ok, msg = mesh_warp.launch_sculpt_brush(self.state.mesh_transform, mode=mode)
        self.state.last_status = msg
        self.state.notify()

    def _on_mw_exit_sculpt_brush(self):
        _ok, msg = mesh_warp.exit_sculpt_brush()
        self.state.last_status = msg
        self.state.notify()

    def _on_mw_mark_key(self):
        fade_f = int(self.mw_fade_spin.value()) if hasattr(self, "mw_fade_spin") else 8
        _ok, msg, _cnt = corrective_sculpt.add_or_update_sculpt_fix(
            self.state.mesh_transform, fade_frames=fade_f
        )
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_mw_del_key(self):
        fade_f = int(self.mw_fade_spin.value()) if hasattr(self, "mw_fade_spin") else 8
        _ok, msg = corrective_sculpt.delete_sculpt_fix(
            self.state.mesh_transform, fade_frames=fade_f
        )
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_mw_clear_keys(self):
        _ok, msg = corrective_sculpt.clear_all_sculpt_fixes(self.state.mesh_transform)
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_mw_open_graph_editor(self):
        _ok, msg = corrective_sculpt.open_graph_editor_for_fixes(self.state.mesh_transform)
        self.state.last_status = msg
        self.status_label.setText(msg)

    def _on_mw_fix_env_changed(self, val: int):
        self.mw_fix_env_lbl.setText(f"{val}%")
        corrective_sculpt.set_corrective_envelope(self.state.mesh_transform, val / 100.0)
        self._refresh_viewport()

    def _on_mw_refine_keys(self):
        if self.mw_preview_btn.isChecked():
            self.mw_preview_btn.blockSignals(True)
            self.mw_preview_btn.setChecked(False)
            self.mw_preview_btn.blockSignals(False)
            mesh_warp.toggle_weight_preview(self.state.mesh_transform, False)

        self.track_progress.setVisible(True)
        self.track_progress.setValue(0)
        self.stop_track_btn.setEnabled(True)

        def on_progress(step_idx: int, total: int, msg: str):
            pct = int(round(100.0 * step_idx / max(1, total)))
            self.track_progress.setValue(pct)
            self.status_label.setText(msg)
            QtWidgets.QApplication.processEvents()

        try:
            _ok, msg = mesh_warp.refine_warp_between_keyframes(
                stiffness=str(self.mw_stiff_combo.currentData() or "absolute_lock"),
                use_ref_anchor=self.mw_ref_anchor_cb.isChecked(),
                use_photometric=self.mw_photo_cb.isChecked(),
                use_face_landmarks=self.mw_lock_lm_cb.isChecked(),
                bake_mode=str(self.mw_bake_combo.currentData() or "adaptive_svd"),
                progress_cb=on_progress,
                start_frame=self.start_frame_spin.value(),
                end_frame=self.end_frame_spin.value(),
            )
        except Exception as exc:
            msg = f"Bidirectional Warp Refine error: {exc}"
        finally:
            self.stop_track_btn.setEnabled(False)
            self.track_progress.setVisible(False)
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_mw_lock_lm_toggled(self, checked: bool):
        self.state.mesh_warp_lock_landmarks = bool(checked)
        self.state.save_to_scene()

    def _on_mw_track_warp(self):
        start_f = self.start_frame_spin.value()
        end_f = self.end_frame_spin.value()
        if end_f == start_f:
            self.state.last_status = "Set a multi-frame Start/End range first."
            self.state.notify()
            return

        if self.mw_preview_btn.isChecked():
            self.mw_preview_btn.blockSignals(True)
            self.mw_preview_btn.setChecked(False)
            self.mw_preview_btn.blockSignals(False)
            mesh_warp.toggle_weight_preview(self.state.mesh_transform, False)

        self.track_progress.setVisible(True)
        self.track_progress.setValue(0)
        self.stop_track_btn.setEnabled(True)

        def on_progress(step_idx: int, total: int, msg: str):
            pct = int(round(100.0 * step_idx / max(1, total)))
            self.track_progress.setValue(pct)
            self.status_label.setText(msg)
            QtWidgets.QApplication.processEvents()

        try:
            _ok, msg = mesh_warp.track_mesh_warp_range(
                start_frame=start_f,
                end_frame=end_f,
                ref_frame=self.mw_ref_spin.value(),
                stiffness=str(self.mw_stiff_combo.currentData() or "absolute_lock"),
                use_ref_anchor=self.mw_ref_anchor_cb.isChecked(),
                use_photometric=self.mw_photo_cb.isChecked(),
                use_face_landmarks=self.mw_lock_lm_cb.isChecked(),
                bake_mode=str(self.mw_bake_combo.currentData() or "adaptive_svd"),
                progress_cb=on_progress,
            )
        except Exception as exc:
            msg = f"Surface Mesh Warp error: {exc}"
        finally:
            self.stop_track_btn.setEnabled(False)
            self.track_progress.setVisible(False)
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_mw_relax_warp(self):
        _ok, msg = mesh_warp.relax_surface_warp(
            self.state.mesh_transform,
            iterations=3,
            strength=0.45,
        )
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_mw_smooth_warp(self):
        _ok, msg = mesh_warp.smooth_surface_warp(
            self.state.mesh_transform,
            self.start_frame_spin.value(),
            self.end_frame_spin.value(),
            window=self.smooth_win_spin.value(),
        )
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_mw_remove_warp(self):
        _ok, msg = mesh_warp.remove_surface_warp(self.state.mesh_transform)
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_mw_envelope_changed(self, val: int):
        self.mw_env_val_lbl.setText(f"{val}%")
        _ok, msg = mesh_warp.set_warp_envelope(self.state.mesh_transform, val / 100.0)
        self.status_label.setText(msg)
        self._refresh_viewport()

    def _refresh_mesh_warp_ui(self):
        w_dict = getattr(self.state, "mesh_warp_weights", {}) or {}
        self.mw_count_lbl.setText(f"{len(w_dict)} active verts")
        can_rs = face_reshape.is_reshapable_mesh(self.state.mesh_transform)
        self.mw_auto_face_btn.setEnabled(can_rs)

        mw_label = mesh_warp.get_warp_node_label(self.state.mesh_transform)
        if mw_label:
            self.mw_node_lbl.setText(f"Active: {mw_label}")
            env_pct = int(round(mesh_warp.get_warp_envelope(self.state.mesh_transform) * 100.0))
            self.mw_env_slider.blockSignals(True)
            self.mw_env_slider.setValue(env_pct)
            self.mw_env_slider.blockSignals(False)
            self.mw_env_val_lbl.setText(f"{env_pct}%")
        else:
            self.mw_node_lbl.setText("No warp deformer")

        self.mw_photo_cb.blockSignals(True)
        self.mw_photo_cb.setChecked(bool(getattr(self.state, "mesh_warp_use_photometric", True)))
        self.mw_photo_cb.blockSignals(False)

        self.mw_bake_combo.blockSignals(True)
        bk_idx = self.mw_bake_combo.findData(str(getattr(self.state, "mesh_warp_bake_mode", "adaptive_svd")))
        if bk_idx >= 0:
            self.mw_bake_combo.setCurrentIndex(bk_idx)
        self.mw_bake_combo.blockSignals(False)

        # Corrective Sculpt Layer pill bar (`geoTrack_correctiveBS`)
        cur_f = self.state.current_frame()
        fixes = corrective_sculpt.list_sculpt_fixes(self.state.mesh_transform)
        while self.mw_keys_layout.count():
            child = self.mw_keys_layout.takeAt(0)
            if child.widget() is not None:
                child.widget().deleteLater()
        if fixes:
            for wf, _alias, _widx in fixes:
                btn = QtWidgets.QPushButton(f"F{wf}")
                btn.setFixedHeight(20)
                btn.setMinimumWidth(36)
                if wf == cur_f:
                    btn.setStyleSheet("background-color: #d4a017; color: #111111; font-weight: bold; padding: 0 5px;")
                else:
                    btn.setStyleSheet("background-color: #2e6b3e; color: white; padding: 0 5px;")
                btn.clicked.connect(lambda _=False, f_num=wf: cmds.currentTime(f_num, edit=True))
                self.mw_keys_layout.addWidget(btn)
            self.mw_keys_layout.addStretch()
        else:
            empty_lbl = QtWidgets.QLabel("None (sculpt mesh & click '+ Sculpt Fix')")
            empty_lbl.setStyleSheet("color: #888888; font-size: 11px;")
            self.mw_keys_layout.addWidget(empty_lbl)
            self.mw_keys_layout.addStretch()

        corr_bs = corrective_sculpt.find_corrective_bs(self.state.mesh_transform)
        if corr_bs and hasattr(self, "mw_fix_env_slider"):
            f_pct = int(round(float(cmds.getAttr(f"{corr_bs}.envelope")) * 100.0))
            self.mw_fix_env_slider.blockSignals(True)
            self.mw_fix_env_slider.setValue(f_pct)
            self.mw_fix_env_slider.blockSignals(False)
            self.mw_fix_env_lbl.setText(f"{f_pct}%")

        self.mw_ref_spin.blockSignals(True)
        self.mw_ref_spin.setValue(int(getattr(self.state, "mesh_warp_ref_frame", 1)))
        self.mw_ref_spin.blockSignals(False)

        self.mw_stiff_combo.blockSignals(True)
        st_idx = self.mw_stiff_combo.findData(str(getattr(self.state, "mesh_warp_stiffness", "absolute_lock")))
        if st_idx >= 0:
            self.mw_stiff_combo.setCurrentIndex(st_idx)
        self.mw_stiff_combo.blockSignals(False)

        self.mw_ref_anchor_cb.blockSignals(True)
        self.mw_ref_anchor_cb.setChecked(bool(getattr(self.state, "mesh_warp_ref_anchor", True)))
        self.mw_ref_anchor_cb.blockSignals(False)

        self.mw_lock_lm_cb.blockSignals(True)
        self.mw_lock_lm_cb.setChecked(bool(getattr(self.state, "mesh_warp_lock_landmarks", True)))
        self.mw_lock_lm_cb.blockSignals(False)

    def _refresh_blendshape_ui(self):
        bs = self.state.blendshape_node
        if bs and not cmds.objExists(bs):
            bs = ""
            self.state.blendshape_node = ""
        if not bs and self.state.mesh_transform and cmds.objExists(self.state.mesh_transform):
            found = face_tracker.find_blendshape_nodes(self.state.mesh_transform)
            if found:
                bs = found[0]
                self.state.blendshape_node = bs

        self.bs_node_edit.setText(bs)
        all_targets = face_tracker.get_blendshape_targets(bs) if bs else []
        active_set = set(self.state.blendshape_targets) if self.state.blendshape_targets else set(all_targets)
        ui_key = (bs, tuple(all_targets), tuple(sorted(active_set)))
        if ui_key != self._last_bs_ui_key:
            self._last_bs_ui_key = ui_key
            self.bs_targets_list.blockSignals(True)
            self.bs_targets_list.clear()
            for t in all_targets:
                item = QtWidgets.QListWidgetItem(t)
                item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
                item.setCheckState(QtCore.Qt.Checked if t in active_set else QtCore.Qt.Unchecked)
                self.bs_targets_list.addItem(item)
            self.bs_targets_list.blockSignals(False)
        self.bs_count_lbl.setText(f"{len([t for t in all_targets if t in active_set])} active")
        self.face_neutral_spin.blockSignals(True)
        self.face_neutral_spin.setValue(int(self.state.face_neutral_frame))
        self.face_neutral_spin.blockSignals(False)

        self.live_reshape_cb.blockSignals(True)
        self.live_reshape_cb.setChecked(bool(self.state.live_reshape_face))
        self.live_reshape_cb.blockSignals(False)

        self.reshape_rigidity_combo.blockSignals(True)
        rig_idx = self.reshape_rigidity_combo.findData(float(self.state.reshape_rigidity))
        if rig_idx < 0 and self.reshape_rigidity_combo.count() > 0:
            rig_val = float(self.state.reshape_rigidity)
            rig_idx = min(
                range(self.reshape_rigidity_combo.count()),
                key=lambda k: abs(float(self.reshape_rigidity_combo.itemData(k) or 3.5) - rig_val),
            )
        if rig_idx >= 0:
            self.reshape_rigidity_combo.setCurrentIndex(rig_idx)
        self.reshape_rigidity_combo.blockSignals(False)

        can_rs = face_reshape.is_reshapable_mesh(self.state.mesh_transform)
        self.mask_hair_btn.setEnabled(can_rs)
        self.mask_eyes_btn.setEnabled(can_rs)
        self.mask_mouth_btn.setEnabled(can_rs)
        self.mask_rigid_face_btn.setEnabled(can_rs)
        self.face_sym_cb.blockSignals(True)
        self.face_sym_cb.setChecked(bool(getattr(self.state, "face_symmetry_coupling", True)))
        self.face_sym_cb.blockSignals(False)
        self.face_refine_rigid_cb.blockSignals(True)
        self.face_refine_rigid_cb.setChecked(bool(getattr(self.state, "face_refine_rigid", False)))
        self.face_refine_rigid_cb.blockSignals(False)
        self.auto_reshape_cur_btn.setEnabled(can_rs)
        self.auto_reshape_multi_btn.setEnabled(can_rs)
        self.reshape_face_btn.setEnabled(can_rs)
        self.reset_shape_btn.setEnabled(can_rs)
        self.live_reshape_cb.setEnabled(can_rs)
        self.reshape_sym_cb.setEnabled(can_rs)
        self.reshape_sym_cb.blockSignals(True)
        self.reshape_sym_cb.setChecked(bool(getattr(self.state, "reshape_lock_symmetry", True)))
        self.reshape_sym_cb.blockSignals(False)
        self.reshape_focal_cb.setEnabled(can_rs)
        self.reshape_focal_cb.blockSignals(True)
        self.reshape_focal_cb.setChecked(bool(getattr(self.state, "reshape_estimate_focal", False)))
        self.reshape_focal_cb.blockSignals(False)
        self.fit_expr_reshape_cb.setEnabled(can_rs)
        self.fit_expr_reshape_cb.blockSignals(True)
        self.fit_expr_reshape_cb.setChecked(bool(getattr(self.state, "reshape_fit_expressions", False)))
        self.fit_expr_reshape_cb.blockSignals(False)
        has_local = bool(getattr(self.state, "local_reshape_handles", []))
        sym_tag = " (Sym)" if getattr(self.state, "reshape_lock_symmetry", True) else ""
        if not can_rs:
            self.reshape_status_lbl.setText("N/A (Use Head/GNM/Mask)")
        elif self.state.identity_coeffs and has_local:
            self.reshape_status_lbl.setText(f"PCA + Elastic{sym_tag}")
        elif self.state.identity_coeffs:
            b_norm = float(sum(v * v for v in self.state.identity_coeffs) ** 0.5)
            self.reshape_status_lbl.setText(f"PCA{sym_tag} (||b||={b_norm:.2f})")
        elif has_local:
            self.reshape_status_lbl.setText(f"Elastic{sym_tag}")
        else:
            self.reshape_status_lbl.setText("Neutral")

    def _refresh_viewport(self):
        try:
            omui2.M3dView.active3dView().refresh(False, True)
        except Exception:
            pass

    def _refresh_ui(self):
        if not _qt_is_valid(self):
            try:
                self.state.remove_listener(self._refresh_ui)
            except Exception:
                pass
            return
        # Fast path while actively dragging a pin: skip heavy widget rebuilds so dragging stays silky smooth
        if self.state.tool_active and self.state.active_pin_id is not None:
            pins = self.state.pins
            cur_f = self.state.current_frame()
            is_pinned_f = self.state.is_frame_pinned(cur_f)
            if pins and is_pinned_f:
                self.error_label.setText(
                    f"F{cur_f} [PINNED] | {len(pins)} pins | Err: {self.state.last_mean_error:.2f}px"
                )
            self.status_label.setText(self.state.last_status)
            p_key = (cur_f, tuple(self.state.get_pinned_frames()))
            if p_key != getattr(self, "_last_pin_keys_bar", None):
                self._last_pin_keys_bar = p_key
                self._rebuild_pin_keys_bar(cur_f)
            return
        self._select_fps_unit_in_combo(camera_utils.get_maya_fps_unit())
        self.mesh_edit.setText(self.state.mesh_transform)

        self.mode_obj_rb.blockSignals(True)
        self.mode_cam_rb.blockSignals(True)
        self.mode_obj_rb.setChecked(self.state.track_mode != "camera")
        self.mode_cam_rb.setChecked(self.state.track_mode == "camera")
        self.mode_obj_rb.blockSignals(False)
        self.mode_cam_rb.blockSignals(False)

        self.keyframe_btn.setText("Key Cam" if self.state.track_mode == "camera" else "Key Mesh")
        self.est_focal_cb.blockSignals(True)
        self.est_focal_cb.setChecked(bool(self.state.estimate_focal))
        self.est_focal_cb.blockSignals(False)
        self.undo_btn.setEnabled(self.state.can_undo())
        self.redo_btn.setEnabled(self.state.can_redo())

        for axis, cb in self.lock_cbs.items():
            cb.blockSignals(True)
            cb.setChecked(self.state.locked_axes.get(axis, False))
            cb.blockSignals(False)

        self.excl_count_lbl.setText(f"{len(self.state.excluded_faces)} faces")
        self.mask2d_edit.setText(os.path.basename(self.state.mask_2d_path) if self.state.mask_2d_path else "")
        self.inv_mask2d_cb.blockSignals(True)
        self.inv_mask2d_cb.setChecked(self.state.mask_2d_invert)
        self.inv_mask2d_cb.blockSignals(False)
        self.seq_mask2d_cb.blockSignals(True)
        self.seq_mask2d_cb.setChecked(self.state.mask_2d_sequence_mode)
        self.seq_mask2d_cb.blockSignals(False)
        self.occ3d_edit.setText(", ".join(self.state.occlusion_meshes))

        self.track_engine_combo.blockSignals(True)
        eng_idx = self.track_engine_combo.findData(str(getattr(self.state, "track_engine", "hybrid_xfeat")))
        if eng_idx >= 0:
            self.track_engine_combo.setCurrentIndex(eng_idx)
        self.track_engine_combo.blockSignals(False)

        self.track_res_combo.blockSignals(True)
        res_idx = self.track_res_combo.findData(int(self.state.track_proxy_max_dim))
        if res_idx >= 0:
            self.track_res_combo.setCurrentIndex(res_idx)
        self.track_res_combo.blockSignals(False)

        self.plate_enhance_combo.blockSignals(True)
        enh_idx = self.plate_enhance_combo.findData(str(getattr(self.state, "track_plate_enhance", "standard")))
        if enh_idx >= 0:
            self.plate_enhance_combo.setCurrentIndex(enh_idx)
        self.plate_enhance_combo.blockSignals(False)

        if hasattr(self, "ae_scale_combo") and _qt_is_valid(self.ae_scale_combo):
            self.ae_scale_combo.blockSignals(True)
            ae_idx = self.ae_scale_combo.findData(float(self.state.ae_export_scale))
            if ae_idx >= 0:
                self.ae_scale_combo.setCurrentIndex(ae_idx)
            self.ae_scale_combo.blockSignals(False)

        self._refresh_blendshape_ui()
        self._refresh_mesh_warp_ui()

        self.track_zoom_cb.blockSignals(True)
        self.track_zoom_cb.setChecked(self.state.track_focal_length)
        self.track_zoom_cb.blockSignals(False)
        self.k1_spin.blockSignals(True)
        self.k2_spin.blockSignals(True)
        self.k1_spin.setValue(self.state.lens_k1)
        self.k2_spin.setValue(self.state.lens_k2)
        self.k1_spin.blockSignals(False)
        self.k2_spin.blockSignals(False)
        self._sync_lens_preset_combo()
        self.cache_lbl.setText(f"{tracker.get_analysis_cache_count()}f cached")

        self._update_gate_indicator()

        self.toggle_tool_btn.blockSignals(True)
        self.toggle_tool_btn.setChecked(self.state.tool_active)
        if self._export_dlg is not None:
            try:
                self._export_dlg.close()
                self._export_dlg.deleteLater()
            except Exception:
                pass
            self._export_dlg = None
        if self.state.tool_active:
            self.toggle_tool_btn.setText("Pin Tool ACTIVE (Click to Exit)")
            self.toggle_tool_btn.setStyleSheet(
                "QPushButton { background-color: #b82929; color: #ffffff; font-weight: bold; border: 1px solid #e05555; border-radius: 3px; }"
                "QPushButton:hover { background-color: #cf3434; }"
                "QPushButton:pressed { background-color: #911f1f; }"
            )
        else:
            self.toggle_tool_btn.setText(
                "Activate Pin Tool   (LMB: Pin  |  Shift+LMB: Del  |  Alt+Drag: Cam)"
            )
            self.toggle_tool_btn.setStyleSheet(
                "QPushButton { background-color: #225b8c; color: #ffffff; font-weight: bold; border: 1px solid #4a8fc4; border-radius: 3px; }"
                "QPushButton:hover { background-color: #2a6da6; }"
                "QPushButton:pressed { background-color: #19456b; }"
            )
        self.toggle_tool_btn.blockSignals(False)

        pins = self.state.pins
        cur_f = self.state.current_frame()
        is_pinned_f = self.state.is_frame_pinned(cur_f)
        self.pins_table.setRowCount(len(pins))
        for row, pin in enumerate(pins):
            tag = "" if self.state.get_target(pin.pin_id, cur_f) is not None else " (ride)"
            id_item = QtWidgets.QTableWidgetItem(f"P{pin.pin_id}{tag}")
            id_item.setTextAlignment(QtCore.Qt.AlignCenter)
            pos_str = f"({pin.local_pos[0]:.2f}, {pin.local_pos[1]:.2f}, {pin.local_pos[2]:.2f})"
            pos_item = QtWidgets.QTableWidgetItem(pos_str)
            err_str = f"{pin.error_px:.2f}" if is_pinned_f else "--"
            err_item = QtWidgets.QTableWidgetItem(err_str)
            err_item.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

            del_btn = QtWidgets.QPushButton("X")
            del_btn.setFixedWidth(26)
            del_btn.clicked.connect(lambda _=False, pid=pin.pin_id: self._delete_pin(pid))

            self.pins_table.setItem(row, 0, id_item)
            self.pins_table.setItem(row, 1, pos_item)
            self.pins_table.setItem(row, 2, err_item)
            self.pins_table.setCellWidget(row, 3, del_btn)

        self._rebuild_pin_keys_bar(cur_f)

        if pins and is_pinned_f:
            self.error_label.setText(
                f"F{cur_f} [PINNED] | {len(pins)} pins | Err: {self.state.last_mean_error:.2f}px"
            )
        elif pins:
            self.error_label.setText(
                f"F{cur_f} [RIDING] | {len(pins)} pins (drag any to pin)"
            )
        else:
            self.error_label.setText(f"F{cur_f} | 0 pins | Pin Keys: {len(self.state.get_pinned_frames())}")

        self.status_label.setText(self.state.last_status)

    def _rebuild_pin_keys_bar(self, cur_f: int):
        pinned_frames = self.state.get_pinned_frames()
        self._last_pin_keys_bar = (cur_f, tuple(pinned_frames))
        while self.pin_keys_layout.count():
            child = self.pin_keys_layout.takeAt(0)
            if child.widget() is not None:
                child.widget().deleteLater()
        if pinned_frames:
            for pf in pinned_frames:
                btn = QtWidgets.QPushButton(f"F{pf}")
                btn.setFixedHeight(22)
                btn.setMinimumWidth(38)
                if pf == cur_f:
                    btn.setStyleSheet(
                        "background-color: #d4a017; color: #111111; font-weight: bold; padding: 0 6px;"
                    )
                else:
                    btn.setStyleSheet(
                        "background-color: #2e6b3e; color: white; padding: 0 6px;"
                    )
                btn.clicked.connect(lambda _=False, frame_num=pf: cmds.currentTime(frame_num, edit=True))
                self.pin_keys_layout.addWidget(btn)
            self.pin_keys_layout.addStretch()
        else:
            empty_lbl = QtWidgets.QLabel("None (place/drag pins to create Pin Keys)")
            empty_lbl.setStyleSheet("color: #888888; font-size: 11px;")
            self.pin_keys_layout.addWidget(empty_lbl)
            self.pin_keys_layout.addStretch()

    def keyPressEvent(self, event):
        mods = event.modifiers()
        if mods & QtCore.Qt.ControlModifier:
            if event.key() == QtCore.Qt.Key_Z:
                if mods & QtCore.Qt.ShiftModifier:
                    self._on_redo()
                else:
                    self._on_undo()
                event.accept()
                return
            if event.key() == QtCore.Qt.Key_Y:
                self._on_redo()
                event.accept()
                return
        super().keyPressEvent(event)

    def closeEvent(self, event):
        self.state.remove_listener(self._refresh_ui)
        for job_attr in ("_time_job_id", "_scene_job_id", "_fps_job_id"):
            jid = getattr(self, job_attr, None)
            if jid is not None and cmds.scriptJob(exists=jid):
                try:
                    cmds.scriptJob(kill=jid, force=True)
                except Exception:
                    pass
                setattr(self, job_attr, None)
        if self._mask_painter_dlg is not None:
            try:
                self._mask_painter_dlg.close()
                self._mask_painter_dlg.deleteLater()
            except Exception:
                pass
            self._mask_painter_dlg = None
        if self._export_dlg is not None:
            try:
                self._export_dlg.close()
                self._export_dlg.deleteLater()
            except Exception:
                pass
            self._export_dlg = None
        if self.state.tool_active:
            try:
                cmds.setToolTo("selectSuperContext")
            except Exception:
                pass
        super().closeEvent(event)


def show_window() -> GeoTrackerWindow:
    global _WINDOW_INSTANCE
    def _cleanup_window(w):
        try:
            if hasattr(w, "state") and hasattr(w, "_refresh_ui"):
                w.state.remove_listener(w._refresh_ui)
            w.close()
            w.deleteLater()
        except Exception:
            pass

    # Close any existing GeoTrackerWindow (even across hot-reloads where _WINDOW_INSTANCE reset)
    for w in list(QtWidgets.QApplication.topLevelWidgets()):
        try:
            if w.objectName() == "mayaGeoTrackerMainWindow":
                _cleanup_window(w)
        except Exception:
            pass
    if _WINDOW_INSTANCE is not None:
        _cleanup_window(_WINDOW_INSTANCE)
    _WINDOW_INSTANCE = GeoTrackerWindow()
    _WINDOW_INSTANCE.show()
    return _WINDOW_INSTANCE
