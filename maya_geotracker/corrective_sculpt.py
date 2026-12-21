"""Non-destructive Corrective Sculpt Layer (`geoTrack_correctiveBS`) for Maya GeoTracker.

Creates a dedicated native Maya `blendShape` evaluated strictly ON TOP of
`geoTrack_faceBS` and `geoTrack_surfaceWarpBS` so re-tracking never overwrites
manual sculpt fixes. Each fix target (`fix_F<frame>`) stores sparse vertex deltas
directly in `inputPointsTarget` (100% Parallel Evaluation safe) and receives real
Maya animation curves (`0 -> 1 -> 0`) editable directly in the Graph Editor.
"""

from typing import List, Optional, Tuple
import numpy as np
import maya.cmds as cmds
import maya.mel as mel
import maya.api.OpenMaya as om2

from maya_geotracker import camera_utils, mesh_warp
import maya_geotracker.state as state_mod


CORRECTIVE_BS_SUFFIX = "geoTrack_correctiveBS"


def _get_mesh_points(mesh_transform: str) -> np.ndarray:
    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)
    pts = fn_mesh.getPoints(om2.MSpace.kObject)
    return np.asarray([[p.x, p.y, p.z] for p in pts], dtype=np.float64)


def find_corrective_bs(mesh_transform: str) -> str:
    """Return the `geoTrack_correctiveBS` blendShape attached to `mesh_transform`, or ''."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return ""
    try:
        hist = cmds.listHistory(mesh_transform, pruneDagObjects=True) or []
        for node in hist:
            if cmds.nodeType(node) == "blendShape" and CORRECTIVE_BS_SUFFIX in node:
                return node
    except Exception:
        pass
    return ""


def _ensure_corrective_bs(mesh_transform: str) -> str:
    """Return existing `geoTrack_correctiveBS`, or create one strictly ON TOP of the deformer stack."""
    existing = find_corrective_bs(mesh_transform)
    if existing:
        return existing
    # Default placement (no frontOfChain) puts this blendShape strictly AFTER faceBS & surfaceWarpBS
    bs_list = cmds.blendShape(mesh_transform, name=CORRECTIVE_BS_SUFFIX)
    bs = bs_list[0]
    try:
        cmds.setAttr(f"{bs}.envelope", 1.0)
    except Exception:
        pass
    return bs


def _resolve_weight_index(bs_node: str, alias_name: str) -> Optional[int]:
    aliases = cmds.aliasAttr(bs_node, query=True) or []
    for i in range(0, len(aliases) - 1, 2):
        if aliases[i] == alias_name:
            plug = aliases[i + 1]
            if "[" in plug and "]" in plug:
                try:
                    return int(plug.split("[", 1)[1].split("]", 1)[0])
                except Exception:
                    pass
    return None


def _write_sparse_delta(bs_node: str, weight_idx: int, delta_arr: np.ndarray) -> int:
    """Write sparse vertex deltas directly into `inputPointsTarget` (Parallel-Eval safe)."""
    item_plug = f"{bs_node}.inputTarget[0].inputTargetGroup[{int(weight_idx)}].inputTargetItem[6000]"
    conns = cmds.listConnections(f"{item_plug}.inputGeomTarget", plugs=True, source=True, destination=False) or []
    for src in conns:
        try:
            cmds.disconnectAttr(src, f"{item_plug}.inputGeomTarget")
        except Exception:
            pass
    nz = np.where(np.linalg.norm(delta_arr, axis=1) > 1e-6)[0]
    if len(nz) == 0:
        cmds.setAttr(f"{item_plug}.inputComponentsTarget", 0, type="componentList")
        cmds.setAttr(f"{item_plug}.inputPointsTarget", 0, type="pointArray")
        return 0
    comp_list = [f"vtx[{int(v)}]" for v in nz]
    pts_list = [
        (float(delta_arr[v, 0]), float(delta_arr[v, 1]), float(delta_arr[v, 2]), 1.0)
        for v in nz
    ]
    cmds.setAttr(f"{item_plug}.inputComponentsTarget", len(comp_list), *comp_list, type="componentList")
    cmds.setAttr(f"{item_plug}.inputPointsTarget", len(pts_list), *pts_list, type="pointArray")
    return int(len(nz))


def list_sculpt_fixes(mesh_transform: str) -> List[Tuple[int, str, int]]:
    """Return sorted list of `(frame, alias_name, weight_idx)` on `geoTrack_correctiveBS`."""
    bs = find_corrective_bs(mesh_transform)
    if not bs:
        return []
    aliases = cmds.aliasAttr(bs, query=True) or []
    out: List[Tuple[int, str, int]] = []
    for i in range(0, len(aliases) - 1, 2):
        name, plug = aliases[i], aliases[i + 1]
        if not name.startswith("fix_F"):
            continue
        try:
            f_num = int(name[5:])
            w_idx = int(plug.split("[", 1)[1].split("]", 1)[0])
            out.append((f_num, name, w_idx))
        except Exception:
            pass
    out.sort(key=lambda item: item[0])
    return out


def _sync_fix_curves(bs_node: str, fixes: List[Tuple[int, str, int]], fade_frames: int) -> None:
    """Apply smooth, non-overshooting crossfade curves (0 -> 1 -> 0) across all fix targets.

    Adjacent fixes automatically crossfade into each other (no mid-gap dip!).
    """
    fade = max(1, int(fade_frames))
    frames = [item[0] for item in fixes]
    n = len(fixes)
    for i, (f_cur, t_name, _w_idx) in enumerate(fixes):
        if not cmds.objExists(f"{bs_node}.{t_name}"):
            continue
        left_f = frames[i - 1] if i > 0 else (f_cur - fade)
        left_f = max(left_f, f_cur - fade) if i == 0 else left_f
        right_f = frames[i + 1] if i + 1 < n else (f_cur + fade)
        right_f = min(right_f, f_cur + fade) if i + 1 == n else right_f

        # Prevent degenerate identical keys
        if left_f >= f_cur:
            left_f = f_cur - 1
        if right_f <= f_cur:
            right_f = f_cur + 1

        try:
            cmds.cutKey(bs_node, attribute=t_name, clear=True)
        except Exception:
            pass
        cmds.setKeyframe(bs_node, attribute=t_name, time=left_f, value=0.0, inTangentType="flat", outTangentType="flat")
        cmds.setKeyframe(bs_node, attribute=t_name, time=f_cur, value=1.0, inTangentType="flat", outTangentType="flat")
        cmds.setKeyframe(bs_node, attribute=t_name, time=right_f, value=0.0, inTangentType="flat", outTangentType="flat")


def add_or_update_sculpt_fix(
    mesh_transform: str,
    frame: Optional[int] = None,
    fade_frames: int = 8,
) -> Tuple[bool, str, int]:
    """Capture current sculpt edits into `geoTrack_correctiveBS.fix_F<frame>` with smooth auto-fade."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False, "Select a valid Target Mesh first.", 0

    state = state_mod.GeoTrackerState.instance()
    f_num = state.current_frame() if frame is None else int(frame)

    # 1. Flush/commit any active Maya Sculpt Brush stroke cleanly before measuring vertices
    try:
        cur_ctx = cmds.currentCtx() or ""
        if "sculpt" in cur_ctx.lower():
            cmds.setToolTo("selectSuperContext")
    except Exception:
        pass

    saved_time = int(round(cmds.currentTime(query=True)))
    try:
        if saved_time != f_num:
            cmds.currentTime(f_num, edit=True)

        # 2. Capture sculpted vertex positions (includes active faceBS + surfaceWarpBS + tweaks)
        V_sculpted = _get_mesh_points(mesh_transform)

        # 3. Cleanly zero temporary tweaks so deltas live solely in geoTrack_correctiveBS
        mesh_warp._zero_mesh_tweaks(mesh_transform)

        bs = _ensure_corrective_bs(mesh_transform)
        t_name = f"fix_F{f_num}"
        w_idx = _resolve_weight_index(bs, t_name)

        if w_idx is not None:
            # Overwriting existing fix: turn ONLY this target off to measure pure pre-fix shape
            old_w = float(cmds.getAttr(f"{bs}.{t_name}"))
            cmds.setAttr(f"{bs}.{t_name}", 0.0)
            V_before = _get_mesh_points(mesh_transform)
            cmds.setAttr(f"{bs}.{t_name}", old_w)
            delta = V_sculpted - V_before
            n_verts = _write_sparse_delta(bs, w_idx, delta)
        else:
            V_before = _get_mesh_points(mesh_transform)
            delta = V_sculpted - V_before
            if float(np.max(np.linalg.norm(delta, axis=1))) <= 1e-5:
                return False, f"No sculpt edit detected at F{f_num}. Use Grab/Smooth/Move on the mesh first.", 0
            m_idxs = cmds.getAttr(f"{bs}.w", multiIndices=True) or []
            next_idx = (max(int(i) for i in m_idxs) + 1) if m_idxs else 0
            cmds.setAttr(f"{bs}.w[{next_idx}]", 0.0)
            try:
                cmds.aliasAttr(t_name, f"{bs}.w[{next_idx}]")
            except Exception:
                pass
            n_verts = _write_sparse_delta(bs, next_idx, delta)

        fixes = list_sculpt_fixes(mesh_transform)
        _sync_fix_curves(bs, fixes, fade_frames=fade_frames)
    finally:
        if int(round(cmds.currentTime(query=True))) != saved_time:
            cmds.currentTime(saved_time, edit=True)

    # Re-evaluate current frame so viewport shows the exact baked fix immediately
    try:
        cmds.currentTime(f_num, edit=True)
    except Exception:
        pass

    msg = f"Saved Sculpt Fix '{t_name}' ({n_verts} verts, {len(fixes)} fix(es) on {bs})."
    state.last_status = msg
    state.notify()
    return True, msg, n_verts


def delete_sculpt_fix(mesh_transform: str, frame: Optional[int] = None, fade_frames: int = 8) -> Tuple[bool, str]:
    """Delete `fix_F<frame>` from `geoTrack_correctiveBS` and re-sync neighbor crossfades."""
    bs = find_corrective_bs(mesh_transform)
    if not bs:
        return False, "No Corrective Sculpt Layer exists on this mesh."
    state = state_mod.GeoTrackerState.instance()
    f_num = state.current_frame() if frame is None else int(frame)
    t_name = f"fix_F{f_num}"
    w_idx = _resolve_weight_index(bs, t_name)
    if w_idx is None:
        return False, f"No Sculpt Fix found at F{f_num}."

    try:
        cmds.cutKey(bs, attribute=t_name, clear=True)
    except Exception:
        pass
    try:
        cmds.setAttr(f"{bs}.w[{w_idx}]", 0.0)
    except Exception:
        pass
    try:
        cmds.aliasAttr(f"{bs}.{t_name}", remove=True)
    except Exception:
        pass
    try:
        cmds.removeMultiInstance(f"{bs}.inputTarget[0].inputTargetGroup[{w_idx}]", b=True)
        cmds.removeMultiInstance(f"{bs}.w[{w_idx}]", b=True)
    except Exception:
        pass

    fixes = list_sculpt_fixes(mesh_transform)
    if fixes:
        _sync_fix_curves(bs, fixes, fade_frames=fade_frames)
    msg = f"Deleted Sculpt Fix '{t_name}' ({len(fixes)} remaining)."
    state.last_status = msg
    state.notify()
    return True, msg


def clear_all_sculpt_fixes(mesh_transform: str) -> Tuple[bool, str]:
    """Remove `geoTrack_correctiveBS` cleanly from `mesh_transform`."""
    bs = find_corrective_bs(mesh_transform)
    if not bs:
        return False, "No Corrective Sculpt Layer to clear."
    try:
        cmds.delete(bs)
    except Exception as exc:
        return False, f"Could not delete '{bs}': {exc}"
    state = state_mod.GeoTrackerState.instance()
    msg = f"Cleared Corrective Sculpt Layer '{bs}'."
    state.last_status = msg
    state.notify()
    return True, msg


def open_graph_editor_for_fixes(mesh_transform: str) -> Tuple[bool, str]:
    """Select `geoTrack_correctiveBS` and open Maya's Graph Editor to tweak fix curves."""
    bs = find_corrective_bs(mesh_transform)
    if not bs:
        return False, "No Corrective Sculpt Layer yet. Click '+ Sculpt Fix' first."
    cmds.select(bs, replace=True)
    try:
        mel.eval("GraphEditor;")
    except Exception:
        pass
    return True, f"Selected '{bs}' in Graph Editor."


def set_corrective_envelope(mesh_transform: str, value_0_1: float) -> bool:
    bs = find_corrective_bs(mesh_transform)
    if not bs:
        return False
    val = max(0.0, min(1.0, float(value_0_1)))
    try:
        cmds.setAttr(f"{bs}.envelope", val)
        return True
    except Exception:
        return False
