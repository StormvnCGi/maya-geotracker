"""Shared state container for Maya GeoTracker v0.9 (scene persistence, masks, axis locks, FaceTrack, undo/redo)."""

from dataclasses import dataclass
import copy
import json
from typing import Callable, Dict, List, Optional, Tuple
import maya.cmds as cmds
import maya.api.OpenMayaAnim as oma2


OVERLAY_NODE_TYPE = "geoTrackerOverlay"
PERSIST_ATTR_NAME = "geoTrackerSessionJson"
AXIS_NAMES = ("tx", "ty", "tz", "rx", "ry", "rz")
TRACK_ENGINES = ("hybrid_xfeat", "hybrid_full", "silhouette", "lk")
PLATE_ENHANCE_MODES = ("standard", "skin_detail", "high_contrast")


@dataclass
class Pin:
    """Represents a 3D anchor pin attached to the target mesh's local surface."""
    pin_id: int
    local_pos: Tuple[float, float, float]  # 3D point in target mesh local space
    error_px: float = 0.0  # Last computed reprojection error in viewport pixels
    tri_verts: Optional[Tuple[int, int, int]] = None
    tri_bary: Optional[Tuple[float, float, float]] = None


class GeoTrackerState:
    """Singleton state shared between the UI, Viewport 2.0 Overlay, Pin Context, and Tracker."""

    _instance: Optional["GeoTrackerState"] = None

    def __init__(self) -> None:
        self.mesh_transform: str = ""
        self.camera_transform: str = ""
        self.track_mode: str = "object"  # "object" or "camera"
        self.pins: List[Pin] = []
        # frame -> {pin_id: (ray_x, ray_y)}
        self.targets_by_frame: Dict[int, Dict[int, Tuple[float, float]]] = {}
        self._next_pin_id: int = 1
        self.active_pin_id: Optional[int] = None
        self.hover_pin_id: Optional[int] = None
        self.auto_solve: bool = True
        self.auto_keyframe: bool = True
        self.estimate_focal: bool = False
        self.tool_active: bool = False
        self.tracking_active: bool = False
        self.cancel_tracking: bool = False
        self.last_mean_error: float = 0.0
        self.last_status: str = "Ready. Load footage/video or pick a mesh & camera."

        # v0.5.0: Surface Mask, 2D Mask, 3D Occlusion Blockers, Lock Axis, Undo/Redo
        self.excluded_faces: List[int] = []
        self.mask_2d_path: str = ""
        self.mask_2d_invert: bool = False
        self.mask_2d_sequence_mode: bool = False
        self.mask_2d_feather_px: int = 0
        self.mask_2d_keyframes: List[int] = []
        self.occlusion_meshes: List[str] = []
        self.locked_axes: Dict[str, bool] = {a: False for a in AXIS_NAMES}

        # v0.6.0: Optics (Lens Distortion k1/k2 & Variable Focal Length / Zoom Tracking)
        self.lens_k1: float = 0.0
        self.lens_k2: float = 0.0
        self.track_focal_length: bool = False

        # v0.8.0: Per-frame tracking confidence diagnostics: frame -> (inliers, total_features)
        self.frame_confidence: Dict[int, Tuple[int, int]] = {}

        # v0.9.0: 4K Proxy Resolution, AE Export Scale, Deformable BlendShape FaceTrack & 3DMM Reshape
        self.track_proxy_max_dim: int = 1920
        self.ae_export_scale: float = 1.0
        self.blendshape_node: str = ""
        self.blendshape_targets: List[str] = []
        self.face_neutral_frame: int = 1
        self.face_symmetry_coupling: bool = True
        self.face_refine_rigid: bool = False
        self.identity_coeffs: List[float] = []
        self.local_reshape_handles: List[dict] = []
        self.live_reshape_face: bool = False
        self.reshape_rigidity: float = 3.5
        self.reshape_fit_expressions: bool = False
        self.reshape_lock_symmetry: bool = True
        self.reshape_estimate_focal: bool = False

        # v0.9.5: Open-Source 3D Rigid Object Tracking Suite (XFeat ONNX + SRT3D Silhouette)
        self.track_engine: str = "hybrid_xfeat"
        self.track_plate_enhance: str = "standard"

        # v1.1.0: 3D Surface Mesh Warp (Brush / Soft-Selection Non-Rigid Deform Tracker)
        self.mesh_warp_weights: Dict[int, float] = {}
        self.mesh_warp_ref_frame: int = 1
        self.mesh_warp_stiffness: str = "absolute_lock"
        self.mesh_warp_ref_anchor: bool = True
        self.mesh_warp_lock_landmarks: bool = True
        self.mesh_warp_node: str = ""

        # v1.2.0: Mocha-PowerMesh-Grade Warp (Photometric IC + Warp Keyframes + Adaptive SVD / .mcx Cache)
        self.mesh_warp_use_photometric: bool = True
        self.mesh_warp_bake_mode: str = "adaptive_svd"
        # frame -> {vid: [dx, dy, dz]}
        self.mesh_warp_keyframes: Dict[int, Dict[int, List[float]]] = {}

        self._undo_stack: List[dict] = []
        self._redo_stack: List[dict] = []
        self._max_undo: int = 40

        self._listeners: List[Callable[[], None]] = []

    @classmethod
    def instance(cls) -> "GeoTrackerState":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def add_listener(self, callback: Callable[[], None]) -> None:
        if callback not in self._listeners:
            self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[], None]) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def notify(self) -> None:
        for cb in list(self._listeners):
            try:
                cb()
            except Exception:
                pass

    @staticmethod
    def current_frame() -> int:
        try:
            return int(round(oma2.MAnimControl.currentTime().value))
        except Exception:
            return 1

    def active_target_node(self) -> str:
        """Return the transform node being animated (mesh in Object mode, camera in Camera mode)."""
        return self.camera_transform if self.track_mode == "camera" else self.mesh_transform

    def get_pinned_frames(self) -> List[int]:
        return sorted(f for f, tmap in self.targets_by_frame.items() if tmap)

    def get_worst_tracked_frame(self) -> Optional[Tuple[int, int, int]]:
        """Return (frame, inliers, total) for the lowest-confidence non-pinned tracked frame, or None."""
        pinned = set(self.get_pinned_frames())
        candidates = [
            (f, inl, tot)
            for f, (inl, tot) in self.frame_confidence.items()
            if f not in pinned and tot > 0
        ]
        if not candidates:
            return None
        # Rank by lowest inlier count (primary) and lowest inlier ratio (secondary)
        return min(candidates, key=lambda item: (item[1], item[1] / float(max(1, item[2]))))

    def is_frame_pinned(self, frame: Optional[int] = None) -> bool:
        f = self.current_frame() if frame is None else int(frame)
        return bool(self.targets_by_frame.get(f))

    def get_target(self, pin_id: int, frame: Optional[int] = None) -> Optional[Tuple[float, float]]:
        f = self.current_frame() if frame is None else int(frame)
        return self.targets_by_frame.get(f, {}).get(pin_id)

    def set_target(
        self, pin_id: int, ray_x: float, ray_y: float, frame: Optional[int] = None
    ) -> None:
        f = self.current_frame() if frame is None else int(frame)
        self.targets_by_frame.setdefault(f, {})[pin_id] = (float(ray_x), float(ray_y))

    # ------------------------------------------------------------------
    # Undo / Redo for Pins & Pose
    # ------------------------------------------------------------------

    def _capture_snapshot(self) -> dict:
        target = self.active_target_node()
        cur_f = self.current_frame()
        pose = None
        if target and cmds.objExists(target):
            try:
                pose = {a: float(cmds.getAttr(f"{target}.{a}")) for a in AXIS_NAMES}
            except Exception:
                pose = None
        bs_weights: Optional[Dict[str, float]] = None
        bs = self.blendshape_node
        if bs and cmds.objExists(bs) and cmds.nodeType(bs) == "blendShape":
            try:
                t_names = cmds.listAttr(f"{bs}.w", multi=True) or []
                bs_weights = {str(t): float(cmds.getAttr(f"{bs}.{t}")) for t in t_names if t}
            except Exception:
                bs_weights = None
        return {
            "frame": cur_f,
            "target_node": target,
            "pose": pose,
            "next_pin_id": self._next_pin_id,
            "pins": [
                Pin(p.pin_id, p.local_pos, p.error_px, p.tri_verts, p.tri_bary)
                for p in self.pins
            ],
            "targets_by_frame": copy.deepcopy(self.targets_by_frame),
            "identity_coeffs": list(self.identity_coeffs),
            "local_reshape_handles": copy.deepcopy(self.local_reshape_handles),
            "reshape_lock_symmetry": bool(self.reshape_lock_symmetry),
            "bs_node": bs if bs_weights is not None else "",
            "bs_weights": bs_weights,
        }

    def _restore_snapshot(self, snap: dict) -> None:
        self.pins = [
            Pin(p.pin_id, p.local_pos, p.error_px, p.tri_verts, p.tri_bary)
            for p in snap["pins"]
        ]
        self.targets_by_frame = copy.deepcopy(snap["targets_by_frame"])
        self._next_pin_id = int(snap["next_pin_id"])
        self.active_pin_id = None
        self.hover_pin_id = None

        prev_coeffs = list(self.identity_coeffs)
        prev_handles = copy.deepcopy(self.local_reshape_handles)
        prev_sym = bool(self.reshape_lock_symmetry)
        new_coeffs = list(snap.get("identity_coeffs", []))
        new_handles = copy.deepcopy(snap.get("local_reshape_handles", []))
        new_sym = bool(snap.get("reshape_lock_symmetry", self.reshape_lock_symmetry))
        if new_coeffs != prev_coeffs or new_handles != prev_handles or new_sym != prev_sym:
            self.identity_coeffs = new_coeffs
            self.local_reshape_handles = new_handles
            self.reshape_lock_symmetry = new_sym
            if self.mesh_transform and cmds.objExists(self.mesh_transform):
                try:
                    from maya_geotracker import face_reshape
                    face_reshape.apply_face_shape(
                        self.mesh_transform,
                        new_coeffs,
                        local_handles=new_handles,
                        lock_symmetry=new_sym,
                        update_pins=False,
                    )
                except Exception:
                    pass

        target = snap.get("target_node") or self.active_target_node()
        pose = snap.get("pose")
        snap_f = snap.get("frame")
        if snap_f is not None and snap_f != self.current_frame():
            try:
                cmds.currentTime(snap_f, edit=True)
            except Exception:
                pass
        bs_node = snap.get("bs_node") or self.blendshape_node
        bs_weights = snap.get("bs_weights")
        if bs_weights and bs_node and cmds.objExists(bs_node) and cmds.nodeType(bs_node) == "blendShape":
            try:
                for t_name, w_val in bs_weights.items():
                    plug = f"{bs_node}.{t_name}"
                    if cmds.objExists(plug) and not cmds.getAttr(plug, lock=True):
                        cmds.setAttr(plug, float(w_val))
                        if self.auto_keyframe:
                            cmds.setKeyframe(bs_node, attribute=t_name, value=float(w_val))
            except Exception:
                pass
        if target and pose and cmds.objExists(target):
            try:
                for a, val in pose.items():
                    cmds.setAttr(f"{target}.{a}", val)
                if self.auto_keyframe:
                    cmds.setKeyframe(target, attribute=list(AXIS_NAMES))
                    is_pin = self.is_frame_pinned(self.current_frame())
                    cmds.keyframe(
                        target,
                        attribute=list(AXIS_NAMES),
                        time=(self.current_frame(), self.current_frame()),
                        edit=True,
                        tickDrawSpecial=is_pin,
                    )
            except Exception:
                pass
        self.save_to_scene()
        self.notify()

    def push_undo(self) -> None:
        """Save current pins + pose onto the Undo stack before a modifying operation."""
        self._undo_stack.append(self._capture_snapshot())
        if len(self._undo_stack) > self._max_undo:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    def can_redo(self) -> bool:
        return bool(self._redo_stack)

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        self._redo_stack.append(self._capture_snapshot())
        snap = self._undo_stack.pop()
        self._restore_snapshot(snap)
        self.last_status = f"Undo (remaining: {len(self._undo_stack)})"
        self.notify()
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        self._undo_stack.append(self._capture_snapshot())
        snap = self._redo_stack.pop()
        self._restore_snapshot(snap)
        self.last_status = f"Redo (remaining: {len(self._redo_stack)})"
        self.notify()
        return True

    # ------------------------------------------------------------------
    # Pin Operations
    # ------------------------------------------------------------------

    def add_pin(
        self,
        local_pos: Tuple[float, float, float],
        ray_x: float,
        ray_y: float,
        frame: Optional[int] = None,
        record_undo: bool = True,
    ) -> Pin:
        if record_undo:
            self.push_undo()
        f = self.current_frame() if frame is None else int(frame)
        pin = Pin(
            pin_id=self._next_pin_id,
            local_pos=(float(local_pos[0]), float(local_pos[1]), float(local_pos[2])),
        )
        self._next_pin_id += 1
        self.pins.append(pin)
        self.targets_by_frame.setdefault(f, {})[pin.pin_id] = (float(ray_x), float(ray_y))
        self.active_pin_id = pin.pin_id
        self.save_to_scene()
        self.notify()
        return pin

    def get_pin(self, pin_id: int) -> Optional[Pin]:
        for p in self.pins:
            if p.pin_id == pin_id:
                return p
        return None

    def remove_pin(self, pin_id: int, record_undo: bool = True) -> bool:
        for i, p in enumerate(self.pins):
            if p.pin_id == pin_id:
                if record_undo:
                    self.push_undo()
                self.pins.pop(i)
                for f in list(self.targets_by_frame.keys()):
                    self.targets_by_frame[f].pop(pin_id, None)
                    if not self.targets_by_frame[f]:
                        self.targets_by_frame.pop(f, None)
                if self.active_pin_id == pin_id:
                    self.active_pin_id = None
                if self.hover_pin_id == pin_id:
                    self.hover_pin_id = None
                self.save_to_scene()
                self.notify()
                return True
        return False

    def clear_frame_targets(self, frame: Optional[int] = None, delete_maya_key: bool = False) -> None:
        """Unpin the current frame (optionally deleting the Maya transform keyframe at that frame)."""
        self.push_undo()
        f = self.current_frame() if frame is None else int(frame)
        self.targets_by_frame.pop(f, None)
        self.last_mean_error = 0.0

        target = self.active_target_node()
        if target and cmds.objExists(target):
            try:
                if delete_maya_key:
                    cmds.cutKey(target, attribute=list(AXIS_NAMES), time=(f, f), clear=True)
                else:
                    cmds.keyframe(
                        target, attribute=list(AXIS_NAMES), time=(f, f), edit=True, tickDrawSpecial=False
                    )
            except Exception:
                pass
        self.save_to_scene()
        self.notify()

    def clear_pins(self) -> None:
        """Remove all 3D pins and all per-frame targets."""
        if self.pins or self.targets_by_frame:
            self.push_undo()
        self.pins.clear()
        self.targets_by_frame.clear()
        self.active_pin_id = None
        self.hover_pin_id = None
        self.last_mean_error = 0.0
        self.save_to_scene()
        self.notify()

    def clear_all_pins(self) -> None:
        self.clear_pins()

    # ------------------------------------------------------------------
    # Scene Persistence (stores pins, masks, axis locks inside Maya .ma/.mb)
    # ------------------------------------------------------------------

    @staticmethod
    def _pin_to_dict(p: Pin) -> dict:
        d = {"pin_id": p.pin_id, "local_pos": list(p.local_pos)}
        if p.tri_verts is not None and p.tri_bary is not None:
            d["tri_verts"] = list(p.tri_verts)
            d["tri_bary"] = list(p.tri_bary)
        return d

    def to_dict(self) -> dict:
        return {
            "version": 6,
            "mesh_transform": self.mesh_transform,
            "camera_transform": self.camera_transform,
            "track_mode": self.track_mode,
            "next_pin_id": self._next_pin_id,
            "pins": [self._pin_to_dict(p) for p in self.pins],
            "targets_by_frame": {
                str(frame): {str(pid): list(xy) for pid, xy in tmap.items()}
                for frame, tmap in self.targets_by_frame.items()
            },
            "excluded_faces": list(self.excluded_faces),
            "mask_2d_path": self.mask_2d_path,
            "mask_2d_invert": bool(self.mask_2d_invert),
            "mask_2d_sequence_mode": bool(self.mask_2d_sequence_mode),
            "mask_2d_feather_px": int(self.mask_2d_feather_px),
            "mask_2d_keyframes": [int(f) for f in sorted(set(self.mask_2d_keyframes))],
            "occlusion_meshes": list(self.occlusion_meshes),
            "locked_axes": {a: bool(self.locked_axes.get(a, False)) for a in AXIS_NAMES},
            "lens_k1": float(self.lens_k1),
            "lens_k2": float(self.lens_k2),
            "track_focal_length": bool(self.track_focal_length),
            "track_proxy_max_dim": int(self.track_proxy_max_dim),
            "ae_export_scale": float(self.ae_export_scale),
            "blendshape_node": self.blendshape_node,
            "blendshape_targets": list(self.blendshape_targets),
            "face_neutral_frame": int(self.face_neutral_frame),
            "face_symmetry_coupling": bool(self.face_symmetry_coupling),
            "face_refine_rigid": bool(self.face_refine_rigid),
            "identity_coeffs": [float(v) for v in self.identity_coeffs],
            "local_reshape_handles": copy.deepcopy(self.local_reshape_handles),
            "live_reshape_face": bool(self.live_reshape_face),
            "reshape_rigidity": float(self.reshape_rigidity),
            "reshape_fit_expressions": bool(self.reshape_fit_expressions),
            "reshape_lock_symmetry": bool(self.reshape_lock_symmetry),
            "reshape_estimate_focal": bool(self.reshape_estimate_focal),
            "track_engine": str(self.track_engine),
            "track_plate_enhance": str(self.track_plate_enhance),
            "mesh_warp_weights": {
                str(int(k)): round(float(v), 4)
                for k, v in self.mesh_warp_weights.items()
                if float(v) > 1e-4
            },
            "mesh_warp_ref_frame": int(self.mesh_warp_ref_frame),
            "mesh_warp_stiffness": str(self.mesh_warp_stiffness),
            "mesh_warp_ref_anchor": bool(self.mesh_warp_ref_anchor),
            "mesh_warp_lock_landmarks": bool(self.mesh_warp_lock_landmarks),
            "mesh_warp_node": str(self.mesh_warp_node),
            "mesh_warp_use_photometric": bool(self.mesh_warp_use_photometric),
            "mesh_warp_bake_mode": str(self.mesh_warp_bake_mode),
            "mesh_warp_keyframes": {
                str(int(f)): {
                    str(int(vid)): [round(float(c), 5) for c in delta]
                    for vid, delta in vmap.items()
                    if len(delta) == 3 and (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]) > 1e-8
                }
                for f, vmap in self.mesh_warp_keyframes.items()
            },
        }

    def from_dict(self, payload: dict) -> None:
        mesh = payload.get("mesh_transform", "")
        cam = payload.get("camera_transform", "")
        self.mesh_transform = mesh if (mesh and cmds.objExists(mesh)) else ""
        self.camera_transform = cam if (cam and cmds.objExists(cam)) else ""
        mode = payload.get("track_mode", "object")
        self.track_mode = mode if mode in ("object", "camera") else "object"

        loaded_pins: List[Pin] = []
        for item in payload.get("pins", []):
            tv = item.get("tri_verts")
            tb = item.get("tri_bary")
            loaded_pins.append(
                Pin(
                    pin_id=int(item["pin_id"]),
                    local_pos=(
                        float(item["local_pos"][0]),
                        float(item["local_pos"][1]),
                        float(item["local_pos"][2]),
                    ),
                    tri_verts=(int(tv[0]), int(tv[1]), int(tv[2])) if tv and len(tv) == 3 else None,
                    tri_bary=(float(tb[0]), float(tb[1]), float(tb[2])) if tb and len(tb) == 3 else None,
                )
            )
        self.pins = loaded_pins
        self.targets_by_frame = {}
        for f_str, tmap in payload.get("targets_by_frame", {}).items():
            f_int = int(f_str)
            self.targets_by_frame[f_int] = {
                int(pid_str): (float(xy[0]), float(xy[1]))
                for pid_str, xy in tmap.items()
            }

        self.excluded_faces = [int(i) for i in payload.get("excluded_faces", [])]
        self.mask_2d_path = str(payload.get("mask_2d_path", "") or "")
        self.mask_2d_invert = bool(payload.get("mask_2d_invert", False))
        self.mask_2d_sequence_mode = bool(payload.get("mask_2d_sequence_mode", False))
        self.mask_2d_feather_px = max(0, min(30, int(payload.get("mask_2d_feather_px", 0) or 0)))
        self.mask_2d_keyframes = sorted({int(f) for f in payload.get("mask_2d_keyframes", [])})
        self.occlusion_meshes = [
            m for m in payload.get("occlusion_meshes", []) if m and cmds.objExists(m)
        ]
        saved_locks = payload.get("locked_axes", {})
        self.locked_axes = {a: bool(saved_locks.get(a, False)) for a in AXIS_NAMES}
        self.lens_k1 = float(payload.get("lens_k1", 0.0) or 0.0)
        self.lens_k2 = float(payload.get("lens_k2", 0.0) or 0.0)
        self.track_focal_length = bool(payload.get("track_focal_length", False))
        self.track_proxy_max_dim = int(payload.get("track_proxy_max_dim", 1920) if payload.get("track_proxy_max_dim") is not None else 1920)
        ae_sc = float(payload.get("ae_export_scale", 1.0) or 1.0)
        self.ae_export_scale = ae_sc if ae_sc > 0.0 else 1.0
        bs_node = str(payload.get("blendshape_node", "") or "")
        self.blendshape_node = bs_node if (bs_node and cmds.objExists(bs_node)) else ""
        self.blendshape_targets = [str(t) for t in payload.get("blendshape_targets", []) if t]
        self.face_neutral_frame = int(payload.get("face_neutral_frame", 1) if payload.get("face_neutral_frame") is not None else 1)
        sym_cpl = payload.get("face_symmetry_coupling", True)
        self.face_symmetry_coupling = True if sym_cpl is None else bool(sym_cpl)
        ref_rig = payload.get("face_refine_rigid", False)
        self.face_refine_rigid = False if ref_rig is None else bool(ref_rig)
        self.identity_coeffs = [float(v) for v in payload.get("identity_coeffs", [])]
        raw_handles = payload.get("local_reshape_handles", [])
        self.local_reshape_handles = copy.deepcopy(raw_handles) if isinstance(raw_handles, list) else []
        self.live_reshape_face = bool(payload.get("live_reshape_face", False))
        rig = float(payload.get("reshape_rigidity", 3.5) or 3.5)
        self.reshape_rigidity = rig if rig > 0.0 else 3.5
        fit_expr = payload.get("reshape_fit_expressions", False)
        self.reshape_fit_expressions = False if fit_expr is None else bool(fit_expr)
        lock_sym = payload.get("reshape_lock_symmetry", True)
        self.reshape_lock_symmetry = True if lock_sym is None else bool(lock_sym)
        est_fl = payload.get("reshape_estimate_focal", False)
        self.reshape_estimate_focal = False if est_fl is None else bool(est_fl)
        eng = str(payload.get("track_engine", "hybrid_xfeat") or "hybrid_xfeat")
        self.track_engine = eng if eng in TRACK_ENGINES else "hybrid_xfeat"
        enh = str(payload.get("track_plate_enhance", "standard") or "standard")
        self.track_plate_enhance = enh if enh in PLATE_ENHANCE_MODES else "standard"
        raw_mw = payload.get("mesh_warp_weights", {})
        if isinstance(raw_mw, dict):
            self.mesh_warp_weights = {
                int(k): round(float(v), 4)
                for k, v in raw_mw.items()
                if float(v) > 1e-4
            }
        else:
            self.mesh_warp_weights = {}
        mw_ref = payload.get("mesh_warp_ref_frame", 1)
        self.mesh_warp_ref_frame = int(mw_ref if mw_ref is not None else 1)
        mw_stiff = str(payload.get("mesh_warp_stiffness", "elastic_skin") or "elastic_skin")
        self.mesh_warp_stiffness = mw_stiff if mw_stiff in ("elastic_skin", "soft_cloth", "smooth_low_jitter") else "elastic_skin"
        mw_anc = payload.get("mesh_warp_ref_anchor", True)
        self.mesh_warp_ref_anchor = True if mw_anc is None else bool(mw_anc)
        mw_lm = payload.get("mesh_warp_lock_landmarks", True)
        self.mesh_warp_lock_landmarks = True if mw_lm is None else bool(mw_lm)
        mw_node = str(payload.get("mesh_warp_node", "") or "")
        self.mesh_warp_node = mw_node if (mw_node and cmds.objExists(mw_node)) else ""
        mw_photo = payload.get("mesh_warp_use_photometric", True)
        self.mesh_warp_use_photometric = True if mw_photo is None else bool(mw_photo)
        mw_bmode = str(payload.get("mesh_warp_bake_mode", "adaptive_svd") or "adaptive_svd")
        if mw_bmode == "geom_cache":
            mw_bmode = "lossless"
        self.mesh_warp_bake_mode = mw_bmode if mw_bmode in ("adaptive_svd", "lossless") else "adaptive_svd"
        raw_wk = payload.get("mesh_warp_keyframes", {})
        parsed_wk: Dict[int, Dict[int, List[float]]] = {}
        if isinstance(raw_wk, dict):
            for f_str, vmap in raw_wk.items():
                if not isinstance(vmap, dict):
                    continue
                try:
                    f_int = int(f_str)
                except ValueError:
                    continue
                parsed_vmap: Dict[int, List[float]] = {}
                for vid_str, delta in vmap.items():
                    if isinstance(delta, (list, tuple)) and len(delta) == 3:
                        try:
                            d = [round(float(delta[0]), 5), round(float(delta[1]), 5), round(float(delta[2]), 5)]
                            if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) > 1e-8:
                                parsed_vmap[int(vid_str)] = d
                        except ValueError:
                            continue
                parsed_wk[f_int] = parsed_vmap
        self.mesh_warp_keyframes = parsed_wk

        max_id = max((p.pin_id for p in self.pins), default=0)
        self._next_pin_id = max(int(payload.get("next_pin_id", 1)), max_id + 1)
        self.active_pin_id = None
        self.hover_pin_id = None
        self._undo_stack.clear()
        self._redo_stack.clear()

    def reset_scene_state(self) -> None:
        """Reset all per-scene state back to defaults when opening a fresh/empty scene."""
        self.pins.clear()
        self.targets_by_frame.clear()
        self._next_pin_id = 1
        self.active_pin_id = None
        self.hover_pin_id = None
        self.mesh_transform = ""
        self.camera_transform = ""
        self.track_mode = "object"
        self.estimate_focal = False
        self.excluded_faces = []
        self.mask_2d_path = ""
        self.mask_2d_invert = False
        self.mask_2d_sequence_mode = False
        self.mask_2d_feather_px = 0
        self.mask_2d_keyframes = []
        self.occlusion_meshes = []
        self.locked_axes = {a: False for a in AXIS_NAMES}
        self.lens_k1 = 0.0
        self.lens_k2 = 0.0
        self.track_focal_length = False
        self.frame_confidence = {}
        self.blendshape_node = ""
        self.blendshape_targets = []
        self.face_neutral_frame = 1
        self.face_symmetry_coupling = True
        self.face_refine_rigid = False
        self.identity_coeffs = []
        self.local_reshape_handles = []
        self.live_reshape_face = False
        self.reshape_rigidity = 3.5
        self.reshape_fit_expressions = False
        self.reshape_lock_symmetry = True
        self.reshape_estimate_focal = False
        self.track_engine = "hybrid_xfeat"
        self.track_plate_enhance = "standard"
        self.mesh_warp_weights = {}
        self.mesh_warp_ref_frame = 1
        self.mesh_warp_stiffness = "elastic_skin"
        self.mesh_warp_ref_anchor = True
        self.mesh_warp_lock_landmarks = True
        self.mesh_warp_node = ""
        self.mesh_warp_use_photometric = True
        self.mesh_warp_bake_mode = "adaptive_svd"
        self.mesh_warp_keyframes = {}
        self._undo_stack.clear()
        self._redo_stack.clear()
        self.last_mean_error = 0.0
        self.last_status = "Ready. Load footage/video or pick a mesh & camera."

    def _get_or_create_storage_node(self, create: bool = False) -> Optional[str]:
        """Use a native Maya `network` node for storage so saved pins NEVER turn into unknownDag."""
        try:
            existing = cmds.ls(f"*.{PERSIST_ATTR_NAME}", objectsOnly=True) or []
            # Prefer a native network node if one already exists
            for n in existing:
                if cmds.nodeType(n) == "network":
                    return n
            if not create:
                return existing[0] if existing else None
            node = cmds.createNode("network", name="geoTrackerSessionData")
            return node
        except Exception:
            return None

    def save_to_scene(self) -> bool:
        """Persist current pins, masks, locks, and settings into a native Maya network node."""
        need_node = bool(
            self.pins
            or self.excluded_faces
            or self.mask_2d_path
            or self.mask_2d_keyframes
            or self.occlusion_meshes
            or self.blendshape_node
            or self.identity_coeffs
            or self.local_reshape_handles
            or self.mesh_warp_weights
            or self.mesh_warp_node
            or self.mesh_warp_keyframes
        )
        node = self._get_or_create_storage_node(create=need_node)
        if not node or not cmds.objExists(node):
            return False
        try:
            if not cmds.attributeQuery(PERSIST_ATTR_NAME, node=node, exists=True):
                cmds.addAttr(node, longName=PERSIST_ATTR_NAME, dataType="string", hidden=True)
            data_str = json.dumps(self.to_dict())
            cmds.setAttr(f"{node}.{PERSIST_ATTR_NAME}", data_str, type="string")
            return True
        except Exception:
            return False

    def load_from_scene(self) -> bool:
        """Restore saved GeoTracker pins, masks, and settings from any node (including legacy unknownDag)."""
        try:
            candidates = cmds.ls(f"*.{PERSIST_ATTR_NAME}", objectsOnly=True) or []
        except Exception:
            candidates = []
        if not candidates:
            return False

        # Prefer native network node first, then overlay/unknownDag fallback (for v0.4 scenes!)
        candidates.sort(key=lambda n: 0 if cmds.nodeType(n) == "network" else 1)
        for node in candidates:
            try:
                raw = cmds.getAttr(f"{node}.{PERSIST_ATTR_NAME}") or ""
                if not raw.strip():
                    continue
                payload = json.loads(raw)
                self.from_dict(payload)
                # Migrate legacy unknownDag data onto a native network node automatically
                if cmds.nodeType(node) != "network":
                    self.save_to_scene()
                self.last_status = (
                    f"Restored {len(self.pins)} pin(s) across {len(self.get_pinned_frames())} keyframe(s) from scene."
                )
                self.notify()
                return True
            except Exception:
                continue
        return False
