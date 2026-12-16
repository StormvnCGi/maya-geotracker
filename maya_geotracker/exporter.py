"""1-Click VFX Pipeline Exporter (Alembic .abc, FBX .fbx, Nuke .chan) for Maya GeoTracker."""

import math
import os
from typing import Tuple

import maya.cmds as cmds

from maya_geotracker.state import GeoTrackerState


def _ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def export_alembic(output_path: str, start_frame: int, end_frame: int) -> Tuple[bool, str]:
    """Export Camera + Target Mesh to Alembic (.abc) using Maya's built-in AbcExport."""
    state = GeoTrackerState.instance()
    nodes = [n for n in (state.camera_transform, state.mesh_transform) if n and cmds.objExists(n)]
    if not nodes:
        return False, "No valid Camera or Target Mesh to export."

    try:
        if not cmds.pluginInfo("AbcExport", query=True, loaded=True):
            cmds.loadPlugin("AbcExport", quiet=True)
    except Exception as exc:
        return False, f"Failed to load Maya AbcExport plugin: {exc}"

    _ensure_dir(output_path)
    out_clean = output_path.replace("\\", "/")
    f0, f1 = min(int(start_frame), int(end_frame)), max(int(start_frame), int(end_frame))
    roots = " ".join(f"-root {cmds.ls(n, long=True)[0]}" for n in nodes)
    job = f'-frameRange {f0} {f1} -uvWrite -worldSpace -writeVisibility -dataFormat ogawa {roots} -file "{out_clean}"'
    try:
        cmds.AbcExport(j=job)
    except Exception as exc:
        return False, f"Alembic export failed: {exc}"

    return True, f"Exported Alembic ({', '.join(nodes)}, F{f0}..{f1}) -> {os.path.basename(output_path)}"


def export_fbx(output_path: str, start_frame: int, end_frame: int) -> Tuple[bool, str]:
    """Export Camera + Target Mesh to FBX (.fbx) using Maya's built-in fbxmaya plugin."""
    state = GeoTrackerState.instance()
    nodes = [n for n in (state.camera_transform, state.mesh_transform) if n and cmds.objExists(n)]
    if not nodes:
        return False, "No valid Camera or Target Mesh to export."

    try:
        if not cmds.pluginInfo("fbxmaya", query=True, loaded=True):
            cmds.loadPlugin("fbxmaya", quiet=True)
    except Exception as exc:
        return False, f"Failed to load Maya fbxmaya plugin: {exc}"

    _ensure_dir(output_path)
    out_clean = output_path.replace("\\", "/")
    prev_sel = cmds.ls(selection=True) or []
    try:
        cmds.select(nodes, replace=True)
        cmds.file(out_clean, force=True, options="v=0;", type="FBX export", preserveReferences=True, exportSelected=True)
    except Exception as exc:
        return False, f"FBX export failed: {exc}"
    finally:
        if prev_sel:
            try:
                cmds.select(prev_sel, replace=True)
            except Exception:
                pass

    return True, f"Exported FBX ({', '.join(nodes)}) -> {os.path.basename(output_path)}"


def export_nuke_chan(output_path: str, start_frame: int, end_frame: int) -> Tuple[bool, str]:
    """Export active animated node (Camera or Mesh) to Nuke .chan format: frame tx ty tz rx ry rz vfov."""
    state = GeoTrackerState.instance()
    node = state.active_target_node()
    if not node or not cmds.objExists(node):
        return False, "No valid target node (Camera/Mesh) to export."

    cam_shapes = cmds.listRelatives(state.camera_transform, shapes=True, type="camera", fullPath=True) or [] if (
        state.camera_transform and cmds.objExists(state.camera_transform)
    ) else []
    cam_shape = cam_shapes[0] if cam_shapes else None

    _ensure_dir(output_path)
    f0, f1 = min(int(start_frame), int(end_frame)), max(int(start_frame), int(end_frame))
    lines = []
    for f in range(f0, f1 + 1):
        tx = float(cmds.getAttr(f"{node}.tx", time=f))
        ty = float(cmds.getAttr(f"{node}.ty", time=f))
        tz = float(cmds.getAttr(f"{node}.tz", time=f))
        rx = float(cmds.getAttr(f"{node}.rx", time=f))
        ry = float(cmds.getAttr(f"{node}.ry", time=f))
        rz = float(cmds.getAttr(f"{node}.rz", time=f))

        vfov = 35.0
        if cam_shape:
            fl = float(cmds.getAttr(f"{cam_shape}.focalLength", time=f))
            v_ap_mm = float(cmds.getAttr(f"{cam_shape}.verticalFilmAperture", time=f)) * 25.4
            if fl > 1e-4:
                vfov = math.degrees(2.0 * math.atan(v_ap_mm / (2.0 * fl)))

        lines.append(f"{f} {tx:.6f} {ty:.6f} {tz:.6f} {rx:.6f} {ry:.6f} {rz:.6f} {vfov:.6f}\n")

    try:
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.writelines(lines)
    except Exception as exc:
        return False, f"Nuke .chan export failed: {exc}"

    return True, f"Exported Nuke .chan ({node}, F{f0}..{f1}) -> {os.path.basename(output_path)}"
