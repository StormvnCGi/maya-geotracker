"""PySide6 / PySide2 UI Window for Maya GeoTracker (Maya 2022 - 2026)."""

import os
from typing import Optional

try:
    from PySide6 import QtCore, QtWidgets
    from shiboken6 import wrapInstance
except ImportError:
    from PySide2 import QtCore, QtWidgets
    from shiboken2 import wrapInstance

import maya.cmds as cmds
import maya.OpenMayaUI as omui
import maya.api.OpenMayaUI as omui2

from maya_geotracker.state import GeoTrackerState, AXIS_NAMES
from maya_geotracker import camera_utils, pnp_solver, display_utils, tracker, mesh_presets


_WINDOW_INSTANCE: Optional["GeoTrackerWindow"] = None
_CTX_INSTANCE_NAME = "geoTrackerPinContext1"


def get_maya_main_window() -> Optional[QtWidgets.QWidget]:
    ptr = omui.MQtUtil.mainWindow()
    if ptr is not None:
        return wrapInstance(int(ptr), QtWidgets.QWidget)
    return None


class GeoTrackerWindow(QtWidgets.QDialog):
    WINDOW_TITLE = "Maya GeoTracker v0.5"

    def __init__(self, parent=None):
        super().__init__(parent or get_maya_main_window())
        self.setWindowTitle(self.WINDOW_TITLE)
        self.setMinimumWidth(440)
        self.setWindowFlags(self.windowFlags() ^ QtCore.Qt.WindowContextHelpButtonHint)

        self.state = GeoTrackerState.instance()
        self._time_job_id: Optional[int] = None
        self._scene_job_id: Optional[int] = None

        self._build_ui()
        self._connect_signals()

        self.state.add_listener(self._refresh_ui)
        if not self.state.pins:
            self.state.load_from_scene()
        self._init_scene_fps()
        self._populate_cameras()
        self._sync_timeline_range()
        self._install_script_jobs()
        self._refresh_ui()

    def _build_ui(self):
        root = QtWidgets.QVBoxLayout(self)
        root.setSpacing(8)
        root.setContentsMargins(10, 10, 10, 10)

        # --- 1. Scene Setup ---
        setup_grp = QtWidgets.QGroupBox("1. Scene FPS, Footage, Camera & Target Mesh")
        setup_layout = QtWidgets.QGridLayout(setup_grp)
        setup_layout.setSpacing(6)

        setup_layout.addWidget(QtWidgets.QLabel("Scene FPS:"), 0, 0)
        self.fps_combo = QtWidgets.QComboBox()
        for label, unit in camera_utils.FPS_OPTIONS:
            self.fps_combo.addItem(label, unit)
        self.sync_gate_btn = QtWidgets.QPushButton("Gate OK")
        setup_layout.addWidget(self.fps_combo, 0, 1)
        setup_layout.addWidget(self.sync_gate_btn, 0, 2)

        self.load_plate_btn = QtWidgets.QPushButton("Load Video (.mp4/.mov) or Image Sequence & Auto-Create Camera...")
        self.load_plate_btn.setStyleSheet("background-color: #2d5a3c; color: white; font-weight: bold;")
        self.load_plate_btn.setMinimumHeight(28)
        setup_layout.addWidget(self.load_plate_btn, 1, 0, 1, 3)

        setup_layout.addWidget(QtWidgets.QLabel("Track Mode:"), 2, 0)
        mode_row = QtWidgets.QHBoxLayout()
        self.mode_obj_rb = QtWidgets.QRadioButton("Track Object (Move Mesh)")
        self.mode_cam_rb = QtWidgets.QRadioButton("Track Camera (Move Cam)")
        self.mode_obj_rb.setChecked(self.state.track_mode != "camera")
        self.mode_cam_rb.setChecked(self.state.track_mode == "camera")
        mode_row.addWidget(self.mode_obj_rb)
        mode_row.addWidget(self.mode_cam_rb)
        setup_layout.addLayout(mode_row, 2, 1, 1, 2)

        setup_layout.addWidget(QtWidgets.QLabel("Camera:"), 3, 0)
        self.cam_combo = QtWidgets.QComboBox()
        self.active_cam_btn = QtWidgets.QPushButton("Active View")
        setup_layout.addWidget(self.cam_combo, 3, 1)
        setup_layout.addWidget(self.active_cam_btn, 3, 2)

        setup_layout.addWidget(QtWidgets.QLabel("Target Mesh:"), 4, 0)
        self.mesh_edit = QtWidgets.QLineEdit()
        self.mesh_edit.setReadOnly(True)
        self.mesh_edit.setPlaceholderText("Pick mesh or create a preset below...")
        self.pick_mesh_btn = QtWidgets.QPushButton("From Selection")
        setup_layout.addWidget(self.mesh_edit, 4, 1)
        setup_layout.addWidget(self.pick_mesh_btn, 4, 2)

        setup_layout.addWidget(QtWidgets.QLabel("Quick Preset:"), 5, 0)
        self.preset_combo = QtWidgets.QComboBox()
        self.preset_combo.addItems(mesh_presets.PRESET_NAMES)
        preset_btns = QtWidgets.QHBoxLayout()
        preset_btns.setSpacing(4)
        self.create_preset_btn = QtWidgets.QPushButton("Create")
        self.center_geo_btn = QtWidgets.QPushButton("Center Geo")
        self.center_geo_btn.setToolTip("Move target mesh to center of camera view (KeenTools Center Geo)")
        preset_btns.addWidget(self.create_preset_btn)
        preset_btns.addWidget(self.center_geo_btn)
        setup_layout.addWidget(self.preset_combo, 5, 1)
        setup_layout.addLayout(preset_btns, 5, 2)

        root.addWidget(setup_grp)

        # --- 2. Viewport Wireframe Display (Front-Only & Dimming) ---
        disp_grp = QtWidgets.QGroupBox("2. Mesh Wireframe Display (Mode 4 / Tracking View)")
        disp_layout = QtWidgets.QGridLayout(disp_grp)
        disp_layout.setSpacing(6)

        self.cull_backface_cb = QtWidgets.QCheckBox("Hide Backface Wireframe")
        self.cull_backface_cb.setChecked(True)
        self.wire_color_combo = QtWidgets.QComboBox()
        self.wire_color_combo.addItems(list(display_utils.WIRE_COLOR_PRESETS.keys()))
        disp_layout.addWidget(self.cull_backface_cb, 0, 0, 1, 2)
        disp_layout.addWidget(self.wire_color_combo, 0, 2)

        disp_layout.addWidget(QtWidgets.QLabel("Wire Dim / Opacity:"), 1, 0)
        self.wire_bright_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.wire_bright_slider.setRange(10, 100)
        self.wire_bright_slider.setValue(40)
        self.wire_bright_val = QtWidgets.QLabel("40%")
        self.wire_bright_val.setFixedWidth(36)
        disp_layout.addWidget(self.wire_bright_slider, 1, 1)
        disp_layout.addWidget(self.wire_bright_val, 1, 2)

        disp_btn_row = QtWidgets.QHBoxLayout()
        self.apply_disp_btn = QtWidgets.QPushButton("Apply Clean Wire")
        self.restore_disp_btn = QtWidgets.QPushButton("Restore Original")
        disp_btn_row.addWidget(self.apply_disp_btn)
        disp_btn_row.addWidget(self.restore_disp_btn)
        disp_layout.addLayout(disp_btn_row, 2, 0, 1, 3)

        root.addWidget(disp_grp)

        # --- 3. Interactive Pinning & Pose Solver ---
        pin_grp = QtWidgets.QGroupBox("3. Pinning & Pose Solver (Per-Frame)")
        pin_layout = QtWidgets.QVBoxLayout(pin_grp)
        pin_layout.setSpacing(6)

        self.toggle_tool_btn = QtWidgets.QPushButton("Activate Pin Tool")
        self.toggle_tool_btn.setCheckable(True)
        self.toggle_tool_btn.setMinimumHeight(32)
        pin_layout.addWidget(self.toggle_tool_btn)

        hint = QtWidgets.QLabel("LMB on Mesh: Place & Drag Pin  |  Shift+LMB: Delete  |  Alt+Drag: Camera")
        hint.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        hint.setAlignment(QtCore.Qt.AlignCenter)
        pin_layout.addWidget(hint)

        cb_row = QtWidgets.QHBoxLayout()
        self.auto_solve_cb = QtWidgets.QCheckBox("Auto-Solve")
        self.auto_solve_cb.setChecked(self.state.auto_solve)
        self.auto_key_cb = QtWidgets.QCheckBox("Auto-Key")
        self.auto_key_cb.setChecked(self.state.auto_keyframe)
        self.est_focal_cb = QtWidgets.QCheckBox("Est. Focal (4+ pins)")
        self.est_focal_cb.setChecked(self.state.estimate_focal)
        cb_row.addWidget(self.auto_solve_cb)
        cb_row.addWidget(self.auto_key_cb)
        cb_row.addWidget(self.est_focal_cb)
        pin_layout.addLayout(cb_row)

        solve_row = QtWidgets.QHBoxLayout()
        self.undo_btn = QtWidgets.QPushButton("Undo")
        self.undo_btn.setFixedWidth(48)
        self.redo_btn = QtWidgets.QPushButton("Redo")
        self.redo_btn.setFixedWidth(48)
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
        pin_layout.addLayout(solve_row)

        # Lock Axis row (Tx/Ty/Tz, Rx/Ry/Rz)
        lock_row = QtWidgets.QHBoxLayout()
        lock_row.setSpacing(6)
        lock_lbl = QtWidgets.QLabel("Lock Axis:")
        lock_lbl.setStyleSheet("color: #bbbbbb; font-size: 11px;")
        lock_row.addWidget(lock_lbl)
        self.lock_cbs = {}
        for axis in AXIS_NAMES:
            cb = QtWidgets.QCheckBox(axis.upper())
            cb.setChecked(self.state.locked_axes.get(axis, False))
            self.lock_cbs[axis] = cb
            lock_row.addWidget(cb)
        lock_row.addStretch()
        pin_layout.addLayout(lock_row)

        # Visual Pin Keyframes bar (clickable frame pills so you always see which frames are pinned!)
        keys_bar_row = QtWidgets.QHBoxLayout()
        keys_bar_row.addWidget(QtWidgets.QLabel("Pinned Frames:"))
        self.pin_keys_scroll = QtWidgets.QScrollArea()
        self.pin_keys_scroll.setWidgetResizable(True)
        self.pin_keys_scroll.setFixedHeight(32)
        self.pin_keys_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.pin_keys_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.pin_keys_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.pin_keys_container = QtWidgets.QWidget()
        self.pin_keys_layout = QtWidgets.QHBoxLayout(self.pin_keys_container)
        self.pin_keys_layout.setContentsMargins(0, 0, 0, 0)
        self.pin_keys_layout.setSpacing(4)
        self.pin_keys_scroll.setWidget(self.pin_keys_container)
        keys_bar_row.addWidget(self.pin_keys_scroll, 1)
        pin_layout.addLayout(keys_bar_row)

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
        self.pins_table.setColumnWidth(3, 32)
        self.pins_table.setMinimumHeight(110)
        self.pins_table.setMaximumHeight(160)
        pin_layout.addWidget(self.pins_table)

        table_btns = QtWidgets.QHBoxLayout()
        self.error_label = QtWidgets.QLabel("Frame 1 | 0 pins")
        self.error_label.setStyleSheet("font-weight: bold;")
        self.clear_frame_pins_btn = QtWidgets.QPushButton("Clear Frame")
        self.clear_all_pins_btn = QtWidgets.QPushButton("Clear All")
        table_btns.addWidget(self.error_label)
        table_btns.addStretch()
        table_btns.addWidget(self.clear_frame_pins_btn)
        table_btns.addWidget(self.clear_all_pins_btn)
        pin_layout.addLayout(table_btns)

        root.addWidget(pin_grp)

        # --- 4. Masks & Occlusion (v0.5) ---
        mask_grp = QtWidgets.QGroupBox("4. Masks & Occlusion (Exclude Eyes / Mouth / Obstacles)")
        mask_layout = QtWidgets.QGridLayout(mask_grp)
        mask_layout.setSpacing(5)

        mask_layout.addWidget(QtWidgets.QLabel("Surface Mask:"), 0, 0)
        surf_row = QtWidgets.QHBoxLayout()
        surf_row.setSpacing(4)
        self.excl_faces_btn = QtWidgets.QPushButton("Exclude Selected Faces")
        self.sel_excl_btn = QtWidgets.QPushButton("Select")
        self.sel_excl_btn.setFixedWidth(48)
        self.clear_excl_btn = QtWidgets.QPushButton("Clear")
        self.clear_excl_btn.setFixedWidth(44)
        self.excl_count_lbl = QtWidgets.QLabel("0 faces")
        self.excl_count_lbl.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        surf_row.addWidget(self.excl_faces_btn)
        surf_row.addWidget(self.sel_excl_btn)
        surf_row.addWidget(self.clear_excl_btn)
        surf_row.addWidget(self.excl_count_lbl)
        mask_layout.addLayout(surf_row, 0, 1, 1, 2)

        mask_layout.addWidget(QtWidgets.QLabel("2D Mask:"), 1, 0)
        mask2d_row = QtWidgets.QHBoxLayout()
        mask2d_row.setSpacing(4)
        self.mask2d_edit = QtWidgets.QLineEdit()
        self.mask2d_edit.setReadOnly(True)
        self.mask2d_edit.setPlaceholderText("None (white = occluded)")
        self.load_mask2d_btn = QtWidgets.QPushButton("Load...")
        self.load_mask2d_btn.setFixedWidth(52)
        self.inv_mask2d_cb = QtWidgets.QCheckBox("Inv")
        self.inv_mask2d_cb.setToolTip("Invert 2D mask (black = occluded)")
        self.clear_mask2d_btn = QtWidgets.QPushButton("X")
        self.clear_mask2d_btn.setFixedWidth(24)
        mask2d_row.addWidget(self.mask2d_edit, 1)
        mask2d_row.addWidget(self.load_mask2d_btn)
        mask2d_row.addWidget(self.inv_mask2d_cb)
        mask2d_row.addWidget(self.clear_mask2d_btn)
        mask_layout.addLayout(mask2d_row, 1, 1, 1, 2)

        mask_layout.addWidget(QtWidgets.QLabel("3D Blockers:"), 2, 0)
        occ3d_row = QtWidgets.QHBoxLayout()
        occ3d_row.setSpacing(4)
        self.occ3d_edit = QtWidgets.QLineEdit()
        self.occ3d_edit.setReadOnly(True)
        self.occ3d_edit.setPlaceholderText("None (add 3D hand / mic / glasses meshes)")
        self.add_occ3d_btn = QtWidgets.QPushButton("Add Sel")
        self.add_occ3d_btn.setFixedWidth(56)
        self.clear_occ3d_btn = QtWidgets.QPushButton("Clear")
        self.clear_occ3d_btn.setFixedWidth(44)
        occ3d_row.addWidget(self.occ3d_edit, 1)
        occ3d_row.addWidget(self.add_occ3d_btn)
        occ3d_row.addWidget(self.clear_occ3d_btn)
        mask_layout.addLayout(occ3d_row, 2, 1, 1, 2)

        root.addWidget(mask_grp)

        # --- 5. Auto-Tracking & Refinement ---
        track_grp = QtWidgets.QGroupBox("5. Auto-Track (Optical Flow) & Smooth")
        track_layout = QtWidgets.QVBoxLayout(track_grp)
        track_layout.setSpacing(6)

        range_row = QtWidgets.QHBoxLayout()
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
        track_layout.addLayout(range_row)

        transport_row = QtWidgets.QHBoxLayout()
        track_btn_style = (
            "QPushButton { background-color: #1f7a6e; color: white; font-weight: bold; padding: 4px 8px; }"
            "QPushButton:hover { background-color: #269688; }"
            "QPushButton:pressed { background-color: #165950; }"
        )
        self.track_back_btn = QtWidgets.QPushButton("<< Track Back")
        self.track_back_btn.setStyleSheet(track_btn_style)
        self.track_back_btn.setMinimumHeight(28)
        self.step_back_btn = QtWidgets.QPushButton("< -1")
        self.step_back_btn.setMinimumHeight(28)
        self.step_fwd_btn = QtWidgets.QPushButton("+1 >")
        self.step_fwd_btn.setMinimumHeight(28)
        self.track_fwd_btn = QtWidgets.QPushButton("Track Fwd >>")
        self.track_fwd_btn.setStyleSheet(track_btn_style)
        self.track_fwd_btn.setMinimumHeight(28)
        self.stop_track_btn = QtWidgets.QPushButton("Stop")
        self.stop_track_btn.setMinimumHeight(28)
        self.stop_track_btn.setEnabled(False)
        self.stop_track_btn.setStyleSheet("background-color: #8b2626; color: white; font-weight: bold;")
        transport_row.addWidget(self.track_back_btn)
        transport_row.addWidget(self.step_back_btn)
        transport_row.addWidget(self.step_fwd_btn)
        transport_row.addWidget(self.track_fwd_btn)
        transport_row.addWidget(self.stop_track_btn)
        track_layout.addLayout(transport_row)

        self.track_progress = QtWidgets.QProgressBar()
        self.track_progress.setValue(0)
        self.track_progress.setVisible(False)
        track_layout.addWidget(self.track_progress)

        self.refine_btn = QtWidgets.QPushButton("Refine Between Pin Keys (Bidirectional Zero-Drift)")
        self.refine_btn.setStyleSheet("background-color: #1f5c8a; color: white; font-weight: bold;")
        track_layout.addWidget(self.refine_btn)

        smooth_row = QtWidgets.QHBoxLayout()
        smooth_row.addWidget(QtWidgets.QLabel("Smooth Window:"))
        self.smooth_win_spin = QtWidgets.QSpinBox()
        self.smooth_win_spin.setRange(3, 51)
        self.smooth_win_spin.setSingleStep(2)
        self.smooth_win_spin.setValue(5)
        smooth_row.addWidget(self.smooth_win_spin)
        self.smooth_btn = QtWidgets.QPushButton("Smooth Track (Keep Pin Keys)")
        smooth_row.addWidget(self.smooth_btn)
        track_layout.addLayout(smooth_row)

        root.addWidget(track_grp)

        # --- Status Bar ---
        self.status_label = QtWidgets.QLabel(self.state.last_status)
        self.status_label.setStyleSheet(
            "color: #cccccc; padding: 4px 6px; background: #2b2b2b; border-radius: 3px;"
        )
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

    def _connect_signals(self):
        self.fps_combo.currentIndexChanged.connect(self._on_fps_changed)
        self.sync_gate_btn.clicked.connect(self._on_sync_gate)
        self.pick_mesh_btn.clicked.connect(self._on_pick_mesh)
        self.create_preset_btn.clicked.connect(self._on_create_preset)
        self.center_geo_btn.clicked.connect(self._on_center_geo)
        self.mode_obj_rb.toggled.connect(self._on_track_mode_changed)
        self.active_cam_btn.clicked.connect(self._on_pick_active_cam)
        self.cam_combo.currentTextChanged.connect(self._on_camera_changed)
        self.load_plate_btn.clicked.connect(self._on_load_image_plane)

        self.cull_backface_cb.toggled.connect(self._on_display_changed)
        self.wire_color_combo.currentTextChanged.connect(self._on_display_changed)
        self.wire_bright_slider.valueChanged.connect(self._on_wire_bright_changed)
        self.apply_disp_btn.clicked.connect(self._on_display_changed)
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

        self.excl_faces_btn.clicked.connect(self._on_exclude_selected_faces)
        self.sel_excl_btn.clicked.connect(self._on_select_excluded_faces)
        self.clear_excl_btn.clicked.connect(self._on_clear_excluded_faces)
        self.load_mask2d_btn.clicked.connect(self._on_load_mask_2d)
        self.inv_mask2d_cb.toggled.connect(self._on_invert_mask_2d)
        self.clear_mask2d_btn.clicked.connect(self._on_clear_mask_2d)
        self.add_occ3d_btn.clicked.connect(self._on_add_occ_3d)
        self.clear_occ3d_btn.clicked.connect(self._on_clear_occ_3d)

        self.sync_range_btn.clicked.connect(self._sync_timeline_range)
        self.track_back_btn.clicked.connect(self._on_track_backward)
        self.step_back_btn.clicked.connect(lambda: self._on_track_step(-1))
        self.step_fwd_btn.clicked.connect(lambda: self._on_track_step(1))
        self.track_fwd_btn.clicked.connect(self._on_track_forward)
        self.stop_track_btn.clicked.connect(self._on_stop_tracking)
        self.refine_btn.clicked.connect(self._on_refine_between_pins)
        self.smooth_btn.clicked.connect(self._on_smooth_track)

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

    def _init_scene_fps(self):
        """Sync FPS combo with Maya; default fresh scenes to 25 fps (PAL) safely."""
        cur_unit = camera_utils.get_maya_fps_unit()
        # If fresh scene with no pins yet and Maya is at factory default 24fps, default to 25fps (PAL)
        has_pins = bool(self.state.pins)
        if not has_pins and cur_unit == "film":
            camera_utils.set_maya_fps_safe(camera_utils.DEFAULT_FPS_UNIT)
            cur_unit = camera_utils.DEFAULT_FPS_UNIT
        self._select_fps_unit_in_combo(cur_unit)

    def _select_fps_unit_in_combo(self, unit_name: str):
        self.fps_combo.blockSignals(True)
        idx = self.fps_combo.findData(unit_name)
        if idx < 0:
            idx = self.fps_combo.findData(camera_utils.DEFAULT_FPS_UNIT)
        if idx >= 0:
            self.fps_combo.setCurrentIndex(idx)
        self.fps_combo.blockSignals(False)

    def _on_fps_changed(self, idx: int):
        unit = self.fps_combo.itemData(idx)
        label = self.fps_combo.itemText(idx)
        if unit and camera_utils.set_maya_fps_safe(unit):
            self.state.last_status = f"Scene FPS set to {label} (keyframes kept at exact integer frames)."
            self.state.notify()

    def _on_sync_gate(self):
        cam = self.state.camera_transform
        ok, msg = camera_utils.check_or_sync_camera_gate(cam, apply_sync=True)
        self.state.last_status = msg
        self._update_gate_indicator()
        self.state.notify()
        self._refresh_viewport()

    def _update_gate_indicator(self):
        cam = self.state.camera_transform
        ok, msg = camera_utils.check_or_sync_camera_gate(cam, apply_sync=False)
        if not ok:
            self.sync_gate_btn.setText("Sync Gate!")
            self.sync_gate_btn.setToolTip(msg + " — Click to match Camera Film Gate & Resolution to footage.")
            self.sync_gate_btn.setStyleSheet("background-color: #b86b14; color: white; font-weight: bold;")
        else:
            self.sync_gate_btn.setText("Gate OK")
            self.sync_gate_btn.setToolTip(msg)
            self.sync_gate_btn.setStyleSheet("")

    def _on_scene_opened(self):
        if not self.state.load_from_scene():
            self.state.pins.clear()
            self.state.targets_by_frame.clear()
            self.state.mesh_transform = ""
            self.state.camera_transform = ""
        self._select_fps_unit_in_combo(camera_utils.get_maya_fps_unit())
        self._populate_cameras()
        self._sync_timeline_range()
        self._refresh_ui()

    def _on_track_mode_changed(self, is_object_mode: bool):
        self.state.track_mode = "object" if is_object_mode else "camera"
        self.state.save_to_scene()
        mode_label = "Track Object (Move Mesh)" if is_object_mode else "Track Camera (Move Camera)"
        self.state.last_status = f"Mode switched to: {mode_label}"
        self.state.notify()

    def _on_time_changed(self):
        self.state.active_pin_id = None
        self._refresh_ui()
        self._refresh_viewport()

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

    def _on_pick_mesh(self):
        sel = cmds.ls(selection=True, objectsOnly=True) or []
        for node in sel:
            if cmds.nodeType(node) == "mesh":
                parents = cmds.listRelatives(node, parent=True) or []
                node = parents[0] if parents else node
            shapes = cmds.listRelatives(node, shapes=True, type="mesh") or []
            if shapes:
                self.state.mesh_transform = node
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
        self.state.last_status = f"Camera set to active view: {cam_name}"
        self.state.notify()

    def _on_camera_changed(self, cam_name: str):
        if cam_name:
            self.state.camera_transform = cam_name
            self._refresh_viewport()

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

    # --- Undo / Redo / Lock Axis / Mask handlers ---
    def _on_undo(self):
        if self.state.undo():
            self._refresh_viewport()

    def _on_redo(self):
        if self.state.redo():
            self._refresh_viewport()

    def _on_delete_pin_key(self):
        cur_f = self.state.current_frame()
        self.state.clear_frame_targets(cur_f, delete_maya_key=True)
        self.state.last_status = f"Deleted Pin Keyframe & Maya key at frame {cur_f}."
        self.state.notify()
        self._refresh_viewport()

    def _on_lock_axis_toggled(self, axis: str, checked: bool):
        self.state.locked_axes[axis] = bool(checked)
        self.state.save_to_scene()
        locked = [a.upper() for a, v in self.state.locked_axes.items() if v]
        self.state.last_status = f"Locked axes: {', '.join(locked) if locked else 'None'}"
        self.status_label.setText(self.state.last_status)

    def _on_exclude_selected_faces(self):
        sel = cmds.ls(selection=True, flatten=True) or []
        face_items = [item for item in sel if ".f[" in item]
        if not face_items:
            self.state.last_status = "Select polygon faces (F11) on the target mesh first."
            self.state.notify()
            return

        # Auto-set Target Mesh from selected faces if not set yet!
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

    def _on_load_mask_2d(self):
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select 2D Occlusion Mask Image or Sequence",
            "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.exr *.tga);;All Files (*.*)",
        )
        if not file_path:
            return
        self.state.mask_2d_path = file_path
        self.state.save_to_scene()
        self.state.last_status = f"Loaded 2D Mask: {os.path.basename(file_path)}"
        self.state.notify()

    def _on_invert_mask_2d(self, checked: bool):
        self.state.mask_2d_invert = bool(checked)
        self.state.save_to_scene()

    def _on_clear_mask_2d(self):
        self.state.mask_2d_path = ""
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

    # --- Display handlers ---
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
        ok = display_utils.apply_tracking_display(
            mesh,
            cull_backfaces=self.cull_backface_cb.isChecked(),
            color_rgb=rgb,
            brightness=brightness,
        )
        if ok:
            self.state.last_status = (
                f"Applied front-only wireframe ({preset_name}, {self.wire_bright_slider.value()}%)."
            )
            self.status_label.setText(self.state.last_status)
            self._refresh_viewport()

    def _on_restore_display(self):
        mesh = self.state.mesh_transform
        if mesh and display_utils.restore_original_display(mesh):
            self.state.last_status = f"Restored original wireframe display for {mesh}."
            self.state.notify()
            self._refresh_viewport()

    # --- Pinning handlers ---
    def _on_toggle_tool(self, checked: bool):
        if checked:
            if not cmds.contextInfo(_CTX_INSTANCE_NAME, exists=True):
                cmds.geoTrackerPinContext(_CTX_INSTANCE_NAME)
            cmds.setToolTo(_CTX_INSTANCE_NAME)
        else:
            cmds.setToolTo("selectSuperContext")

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
        cmds.setKeyframe(target, attribute=["tx", "ty", "tz", "rx", "ry", "rz"])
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

    # --- Tracking handlers ---
    def _run_tracking(self, start_f: int, end_f: int):
        self.track_progress.setVisible(True)
        self.track_progress.setValue(0)
        self.stop_track_btn.setEnabled(True)

        def on_progress(step_idx: int, total: int, msg: str):
            pct = int(round(100.0 * step_idx / max(1, total)))
            self.track_progress.setValue(pct)
            self.status_label.setText(msg)
            QtWidgets.QApplication.processEvents()

        ok, msg = tracker.track_range(start_f, end_f, progress_cb=on_progress)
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

        ok, msg = tracker.refine_between_pin_keyframes(progress_cb=on_progress)
        self.stop_track_btn.setEnabled(False)
        self.track_progress.setVisible(False)
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _on_smooth_track(self):
        ok, msg = tracker.smooth_mesh_animation(
            self.state.active_target_node(),
            self.start_frame_spin.value(),
            self.end_frame_spin.value(),
            window=self.smooth_win_spin.value(),
            preserve_pinned_frames=True,
        )
        self.state.last_status = msg
        self.state.notify()
        self._refresh_viewport()

    def _refresh_viewport(self):
        try:
            omui2.M3dView.active3dView().refresh(False, True)
        except Exception:
            pass

    def _refresh_ui(self):
        self.mesh_edit.setText(self.state.mesh_transform)

        self.mode_obj_rb.blockSignals(True)
        self.mode_cam_rb.blockSignals(True)
        self.mode_obj_rb.setChecked(self.state.track_mode != "camera")
        self.mode_cam_rb.setChecked(self.state.track_mode == "camera")
        self.mode_obj_rb.blockSignals(False)
        self.mode_cam_rb.blockSignals(False)
        self.keyframe_btn.setText("Key Cam" if self.state.track_mode == "camera" else "Key Mesh")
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
        self.occ3d_edit.setText(", ".join(self.state.occlusion_meshes))

        self._update_gate_indicator()

        self.toggle_tool_btn.blockSignals(True)
        self.toggle_tool_btn.setChecked(self.state.tool_active)
        if self.state.tool_active:
            self.toggle_tool_btn.setText("Pin Tool ACTIVE (Click to Exit)")
            self.toggle_tool_btn.setStyleSheet(
                "background-color: #2e7d32; color: white; font-weight: bold;"
            )
        else:
            self.toggle_tool_btn.setText("Activate Pin Tool")
            self.toggle_tool_btn.setStyleSheet("")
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

        pinned_frames = self.state.get_pinned_frames()
        # Rebuild clickable Pin Keyframes bar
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

        if pins and is_pinned_f:
            self.error_label.setText(
                f"F{cur_f} [PINNED] | {len(pins)} pins | Err: {self.state.last_mean_error:.2f}px | Keys: {len(pinned_frames)}"
            )
        elif pins:
            self.error_label.setText(
                f"F{cur_f} [RIDING] | {len(pins)} pins (drag any to pin) | Keys: {len(pinned_frames)}"
            )
        else:
            self.error_label.setText(f"F{cur_f} | 0 pins | Pin Keys: {len(pinned_frames)}")

        self.status_label.setText(self.state.last_status)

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
        for job_attr in ("_time_job_id", "_scene_job_id"):
            jid = getattr(self, job_attr, None)
            if jid is not None and cmds.scriptJob(exists=jid):
                try:
                    cmds.scriptJob(kill=jid, force=True)
                except Exception:
                    pass
                setattr(self, job_attr, None)
        if self.state.tool_active:
            try:
                cmds.setToolTo("selectSuperContext")
            except Exception:
                pass
        super().closeEvent(event)


def show_window() -> GeoTrackerWindow:
    global _WINDOW_INSTANCE
    if _WINDOW_INSTANCE is not None:
        try:
            _WINDOW_INSTANCE.close()
            _WINDOW_INSTANCE.deleteLater()
        except Exception:
            pass
    _WINDOW_INSTANCE = GeoTrackerWindow()
    _WINDOW_INSTANCE.show()
    return _WINDOW_INSTANCE
