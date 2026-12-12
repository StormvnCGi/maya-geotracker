"""Shared state container for Maya GeoTracker with persistent 3D pins & per-frame 2D targets."""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import maya.api.OpenMayaAnim as oma2


@dataclass
class Pin:
    """Represents a 3D anchor pin attached to the target mesh's local surface."""
    pin_id: int
    local_pos: Tuple[float, float, float]  # 3D point in target mesh local space
    error_px: float = 0.0  # Last computed reprojection error in viewport pixels


class GeoTrackerState:
    """Singleton state shared between the PySide6 UI, Viewport 2.0 Overlay, Pin Context, and Tracker.

    Pins persist on the 3D mesh across all frames (just like KeenTools GeoTracker):
    - On frames where you place/drag pins, their 2D screen targets are stored in `targets_by_frame[frame]`.
    - On other frames, pins remain visible riding along on the 3D mesh; dragging any pin snapshots
      the other pins on that frame and turns it into a new Pin Keyframe.
    """

    _instance: Optional["GeoTrackerState"] = None

    def __init__(self) -> None:
        self.mesh_transform: str = ""
        self.camera_transform: str = ""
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
        self.last_status: str = "Ready. Pick a mesh and camera, then activate Pin Tool."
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
                self.notify()
                return True
        return False

    def clear_frame_targets(self, frame: Optional[int] = None) -> None:
        """Unpin the current frame (keeps 3D pins on the mesh for other frames)."""
        f = self.current_frame() if frame is None else int(frame)
        self.targets_by_frame.pop(f, None)
        self.last_mean_error = 0.0
        self.notify()

    def clear_pins(self) -> None:
        """Remove all 3D pins and all per-frame targets."""
        self.pins.clear()
        self.targets_by_frame.clear()
        self.active_pin_id = None
        self.hover_pin_id = None
        self.last_mean_error = 0.0
        self.notify()

    def clear_all_pins(self) -> None:
        self.clear_pins()
