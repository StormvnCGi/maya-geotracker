"""Shared state container for Maya GeoTracker with scene persistence & Object/Camera track modes."""

from dataclasses import dataclass
import json
from typing import Callable, Dict, List, Optional, Tuple
import maya.cmds as cmds
import maya.api.OpenMayaAnim as oma2


OVERLAY_NODE_TYPE = "geoTrackerOverlay"
PERSIST_ATTR_NAME = "geoTrackerSessionJson"


@dataclass
class Pin:
    """Represents a 3D anchor pin attached to the target mesh's local surface."""
    pin_id: int
    local_pos: Tuple[float, float, float]  # 3D point in target mesh local space
    error_px: float = 0.0  # Last computed reprojection error in viewport pixels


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

    def add_pin(
        self,
        local_pos: Tuple[float, float, float],
        ray_x: float,
        ray_y: float,
        frame: Optional[int] = None,
    ) -> Pin:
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

    def remove_pin(self, pin_id: int) -> bool:
        for i, p in enumerate(self.pins):
            if p.pin_id == pin_id:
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

    def clear_frame_targets(self, frame: Optional[int] = None) -> None:
        """Unpin the current frame (keeps 3D pins on the mesh for other frames)."""
        f = self.current_frame() if frame is None else int(frame)
        self.targets_by_frame.pop(f, None)
        self.last_mean_error = 0.0
        self.save_to_scene()
        self.notify()

    def clear_pins(self) -> None:
        """Remove all 3D pins and all per-frame targets."""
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
    # Scene Persistence (stores pins & settings inside the Maya .ma/.mb)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "mesh_transform": self.mesh_transform,
            "camera_transform": self.camera_transform,
            "track_mode": self.track_mode,
            "next_pin_id": self._next_pin_id,
            "pins": [
                {"pin_id": p.pin_id, "local_pos": list(p.local_pos)}
                for p in self.pins
            ],
            "targets_by_frame": {
                str(frame): {str(pid): list(xy) for pid, xy in tmap.items()}
                for frame, tmap in self.targets_by_frame.items()
            },
        }

    def from_dict(self, payload: dict) -> None:
        mesh = payload.get("mesh_transform", "")
        cam = payload.get("camera_transform", "")
        self.mesh_transform = mesh if (mesh and cmds.objExists(mesh)) else ""
        self.camera_transform = cam if (cam and cmds.objExists(cam)) else ""
        mode = payload.get("track_mode", "object")
        self.track_mode = mode if mode in ("object", "camera") else "object"

        self.pins = [
            Pin(
                pin_id=int(item["pin_id"]),
                local_pos=(
                    float(item["local_pos"][0]),
                    float(item["local_pos"][1]),
                    float(item["local_pos"][2]),
                ),
            )
            for item in payload.get("pins", [])
        ]
        self.targets_by_frame = {}
        for f_str, tmap in payload.get("targets_by_frame", {}).items():
            f_int = int(f_str)
            self.targets_by_frame[f_int] = {
                int(pid_str): (float(xy[0]), float(xy[1]))
                for pid_str, xy in tmap.items()
            }

        max_id = max((p.pin_id for p in self.pins), default=0)
        self._next_pin_id = max(int(payload.get("next_pin_id", 1)), max_id + 1)
        self.active_pin_id = None
        self.hover_pin_id = None

    def _get_or_create_overlay_node(self, create: bool = False) -> Optional[str]:
        try:
            nodes = cmds.ls(type=OVERLAY_NODE_TYPE) or []
            if nodes:
                return nodes[0]
            if not create:
                return None
            if OVERLAY_NODE_TYPE not in (cmds.allNodeTypes() or []):
                return None
            shape = cmds.createNode(OVERLAY_NODE_TYPE, name="geoTrackerOverlayShape")
            parent = cmds.listRelatives(shape, parent=True, fullPath=True)
            if parent:
                try:
                    cmds.rename(parent[0], "geoTrackerOverlay")
                except Exception:
                    pass
            return shape
        except Exception:
            return None

    def save_to_scene(self) -> bool:
        """Persist current pins, targets, and settings into the Maya scene's overlay node."""
        node = self._get_or_create_overlay_node(create=bool(self.pins))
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
        """Restore saved GeoTracker pins & settings from the currently open Maya scene."""
        node = self._get_or_create_overlay_node(create=False)
        if not node or not cmds.objExists(node):
            return False
        if not cmds.attributeQuery(PERSIST_ATTR_NAME, node=node, exists=True):
            return False
        try:
            raw = cmds.getAttr(f"{node}.{PERSIST_ATTR_NAME}") or ""
            if not raw.strip():
                return False
            payload = json.loads(raw)
            self.from_dict(payload)
            self.last_status = (
                f"Restored {len(self.pins)} pin(s) across {len(self.get_pinned_frames())} keyframe(s) from scene."
            )
            self.notify()
            return True
        except Exception:
            return False
