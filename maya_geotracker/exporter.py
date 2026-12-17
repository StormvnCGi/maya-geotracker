"""1-Click VFX Pipeline Exporter (Alembic .abc, FBX .fbx, Nuke .chan) for Maya GeoTracker."""

import math
import os
from typing import Tuple

import maya.cmds as cmds

import maya_geotracker.state as state_mod


def _ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def _get_export_nodes(state: "state_mod.GeoTrackerState"):
    nodes = [n for n in (state.camera_transform, state.mesh_transform) if n and cmds.objExists(n)]
    if state.mesh_transform:
        loc_grp = f"{state.mesh_transform}_pinLocators_GRP"
        if cmds.objExists(loc_grp):
            nodes.append(loc_grp)
    return nodes


def export_alembic(output_path: str, start_frame: int, end_frame: int) -> Tuple[bool, str]:
    """Export Camera + Target Mesh (+ Pin Locators if present) to Alembic (.abc)."""
    state = state_mod.GeoTrackerState.instance()
    nodes = _get_export_nodes(state)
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
    """Export Camera + Target Mesh (+ Pin Locators if present) to FBX (.fbx)."""
    state = state_mod.GeoTrackerState.instance()
    nodes = _get_export_nodes(state)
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
    state = state_mod.GeoTrackerState.instance()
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


def create_locators_from_pins(
    bake_world_space: bool = False,
    start_frame: int = 1,
    end_frame: int = 100,
) -> Tuple[bool, str]:
    """Create Maya 3D spaceLocators at every Pin's exact 3D surface position (for FX / Props / Nuke).

    Args:
        bake_world_space: If False, parents locators under Target Mesh (live follow).
                          If True, bakes world-space T/R keyframes across [start_frame, end_frame].
    """
    state = state_mod.GeoTrackerState.instance()
    mesh = state.mesh_transform
    if not mesh or not cmds.objExists(mesh):
        return False, "Select a valid Target Mesh first."
    if not state.pins:
        return False, "Place at least 1 Pin on the mesh first."

    grp_name = f"{mesh}_pinLocators_GRP"
    if cmds.objExists(grp_name):
        cmds.delete(grp_name)

    created = []
    if not bake_world_space:
        grp = cmds.group(empty=True, name=grp_name)
        cmds.parent(grp, mesh, relative=True)
        for pin in state.pins:
            loc = cmds.spaceLocator(name=f"null_geoTrack_Pin{pin.pin_id}")[0]
            cmds.parent(loc, grp, relative=True)
            cmds.setAttr(f"{loc}.translate", pin.local_pos[0], pin.local_pos[1], pin.local_pos[2])
            cmds.setAttr(f"{loc}.localScale", 0.5, 0.5, 0.5)
            created.append(loc)
        cmds.select(created, replace=True)
        return True, f"Created {len(created)} live 3D Locator(s) (null_*) parented under '{mesh}'."

    # World-space bake mode: temporarily parent to mesh, bake world-space T/R across range, then unparent
    f0, f1 = min(int(start_frame), int(end_frame)), max(int(start_frame), int(end_frame))
    grp = cmds.group(empty=True, name=grp_name)
    tmp_locs = []
    for pin in state.pins:
        tmp = cmds.spaceLocator(name=f"__tmp_pin_{pin.pin_id}")[0]
        cmds.parent(tmp, mesh, relative=True)
        cmds.setAttr(f"{tmp}.translate", pin.local_pos[0], pin.local_pos[1], pin.local_pos[2])

        loc = cmds.spaceLocator(name=f"null_geoTrack_Pin{pin.pin_id}")[0]
        cmds.parent(loc, grp)
        cmds.setAttr(f"{loc}.localScale", 0.5, 0.5, 0.5)
        tmp_locs.append((tmp, loc))
        created.append(loc)

    orig_t = cmds.currentTime(query=True)
    try:
        for f in range(f0, f1 + 1):
            cmds.currentTime(f, edit=True)
            for tmp, loc in tmp_locs:
                pos = cmds.xform(tmp, query=True, worldSpace=True, translation=True)
                rot = cmds.xform(tmp, query=True, worldSpace=True, rotation=True)
                cmds.setKeyframe(loc, attribute="tx", time=f, value=pos[0])
                cmds.setKeyframe(loc, attribute="ty", time=f, value=pos[1])
                cmds.setKeyframe(loc, attribute="tz", time=f, value=pos[2])
                cmds.setKeyframe(loc, attribute="rx", time=f, value=rot[0])
                cmds.setKeyframe(loc, attribute="ry", time=f, value=rot[1])
                cmds.setKeyframe(loc, attribute="rz", time=f, value=rot[2])
    finally:
        cmds.currentTime(orig_t, edit=True)
        for tmp, _loc in tmp_locs:
            if cmds.objExists(tmp):
                cmds.delete(tmp)

    cmds.select(created, replace=True)
    return True, f"Baked {len(created)} world-space 3D Locator(s) (F{f0}..{f1}) in '{grp_name}'."


def export_after_effects_ma(
    output_path: str,
    start_frame: int,
    end_frame: int,
    world_scale: float = 1.0,
) -> Tuple[bool, str]:
    """Export a clean Maya ASCII (.ma) containing baked Camera + `null_*` 3D Locators for After Effects."""
    state = state_mod.GeoTrackerState.instance()
    cam = state.camera_transform
    mesh = state.mesh_transform
    if not cam or not cmds.objExists(cam):
        return False, "Select a valid Camera first."

    s = float(world_scale) if float(world_scale) > 0.0 else 1.0
    f0, f1 = min(int(start_frame), int(end_frame)), max(int(start_frame), int(end_frame))
    src_cam_shapes = cmds.listRelatives(cam, shapes=True, type="camera", fullPath=True) or []
    if not src_cam_shapes:
        return False, f"Camera shape not found for '{cam}'."
    src_cam_shape = src_cam_shapes[0]

    # Create temporary clean baked camera (no imagePlane or custom plugin links) + world-space `null_*` locators
    ae_cam, ae_cam_shape = cmds.camera(name="AE_geoTrackCam")
    for attr in ("horizontalFilmAperture", "verticalFilmAperture", "filmFit"):
        try:
            cmds.setAttr(f"{ae_cam_shape}.{attr}", cmds.getAttr(f"{src_cam_shape}.{attr}"))
        except Exception:
            pass

    null_vis_scale = min(max(0.5 * s, 0.5), 50.0)
    tmp_parents = []
    ae_nulls = []
    if mesh and cmds.objExists(mesh) and state.pins:
        for pin in state.pins:
            tmp = cmds.spaceLocator(name=f"__ae_tmp_pin_{pin.pin_id}")[0]
            cmds.parent(tmp, mesh, relative=True)
            cmds.setAttr(f"{tmp}.translate", pin.local_pos[0], pin.local_pos[1], pin.local_pos[2])

            null_loc = cmds.spaceLocator(name=f"null_Pin{pin.pin_id}")[0]
            cmds.setAttr(f"{null_loc}.localScale", null_vis_scale, null_vis_scale, null_vis_scale)
            tmp_parents.append((tmp, null_loc))
            ae_nulls.append(null_loc)
    elif mesh and cmds.objExists(mesh):
        # No pins placed: export mesh center as `null_TargetMesh`
        null_loc = cmds.spaceLocator(name="null_TargetMesh")[0]
        cmds.setAttr(f"{null_loc}.localScale", null_vis_scale, null_vis_scale, null_vis_scale)
        tmp_parents.append((mesh, null_loc))
        ae_nulls.append(null_loc)

    orig_t = cmds.currentTime(query=True)
    prev_sel = cmds.ls(selection=True) or []
    try:
        for f in range(f0, f1 + 1):
            cmds.currentTime(f, edit=True)
            c_pos = cmds.xform(cam, query=True, worldSpace=True, translation=True)
            c_rot = cmds.xform(cam, query=True, worldSpace=True, rotation=True)
            fl = float(cmds.getAttr(f"{src_cam_shape}.focalLength"))
            for a, v in zip(("tx", "ty", "tz"), c_pos):
                cmds.setKeyframe(ae_cam, attribute=a, time=f, value=float(v) * s)
            for a, v in zip(("rx", "ry", "rz"), c_rot):
                cmds.setKeyframe(ae_cam, attribute=a, time=f, value=v)
            cmds.setKeyframe(ae_cam_shape, attribute="focalLength", time=f, value=fl)

            for src_node, null_loc in tmp_parents:
                p = cmds.xform(src_node, query=True, worldSpace=True, translation=True)
                r = cmds.xform(src_node, query=True, worldSpace=True, rotation=True)
                for a, v in zip(("tx", "ty", "tz"), p):
                    cmds.setKeyframe(null_loc, attribute=a, time=f, value=float(v) * s)
                for a, v in zip(("rx", "ry", "rz"), r):
                    cmds.setKeyframe(null_loc, attribute=a, time=f, value=v)

        _ensure_dir(output_path)
        out_clean = output_path.replace("\\", "/")
        export_list = [ae_cam] + ae_nulls
        cmds.select(export_list, replace=True)
        cmds.file(out_clean, force=True, type="mayaAscii", exportSelected=True)
    except Exception as exc:
        return False, f"After Effects .ma export failed: {exc}"
    finally:
        cmds.currentTime(orig_t, edit=True)
        for cleanup_node in [ae_cam] + ae_nulls + [t for t, _ in tmp_parents if t != mesh]:
            if cmds.objExists(cleanup_node):
                try:
                    cmds.delete(cleanup_node)
                except Exception:
                    pass
        if prev_sel:
            try:
                cmds.select([n for n in prev_sel if cmds.objExists(n)], replace=True)
            except Exception:
                pass

    scale_tag = f", Scale x{s:g}" if abs(s - 1.0) > 1e-4 else ""
    return True, (
        f"Exported After Effects (.ma) with Camera + {len(ae_nulls)} null_* layer(s) "
        f"(F{f0}..{f1}{scale_tag}) -> {os.path.basename(output_path)}"
    )
