"""KeenTools FaceBuilder-style 3DMM Reshape Face Solver (ICT-FaceKit PCA Identity Fitting)."""

import json
import math
import os
from typing import Callable, List, Optional, Tuple

import numpy as np
import cv2
from scipy.optimize import least_squares

import maya.cmds as cmds
import maya.api.OpenMaya as om2
import maya.api.OpenMayaUI as omui2

import maya_geotracker.state as state_mod
from maya_geotracker import camera_utils, mesh_presets, tracker


# Cached raw archive: (neutral_verts (N_full, 3) float64, deltas (K, N_full, 3) float64, lm68_vert_ids (68,))
_IDENTITY_ARCHIVE_CACHE: Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = None
_FACS_ARCHIVE_CACHE: Optional[Tuple[List[str], np.ndarray]] = None
_PFLD_NET_CACHE = None

# Official WFLW 98-point -> Multi-PIE / iBUG 68-point mapping
_WFLW_98_TO_IBUG_68 = [
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
    33, 34, 35, 36, 37, 42, 43, 44, 45, 46,
    51, 52, 53, 54, 55, 56, 57, 58, 59,
    60, 61, 63, 64, 65, 67, 68, 69, 71, 72, 73, 75,
    76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87,
    88, 89, 90, 91, 92, 93, 94, 95,
]


def _get_identity_archive() -> Tuple[np.ndarray, np.ndarray]:
    global _IDENTITY_ARCHIVE_CACHE
    if _IDENTITY_ARCHIVE_CACHE is not None:
        return _IDENTITY_ARCHIVE_CACHE[0], _IDENTITY_ARCHIVE_CACHE[1]
    npz_path = mesh_presets.ICT_IDENTITY_NPZ
    if not os.path.isfile(npz_path):
        raise RuntimeError(f"Missing identity basis file: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as data:
        neutral = np.asarray(data["neutral_verts"], dtype=np.float64)
        deltas = np.asarray(data["deltas"], dtype=np.float64)
        lm68 = np.asarray(data["lm68_vert_ids"], dtype=np.int32) if "lm68_vert_ids" in data else None
    _IDENTITY_ARCHIVE_CACHE = (neutral, deltas, lm68)
    return neutral, deltas


def _get_lm68_ids_full() -> Optional[np.ndarray]:
    _get_identity_archive()
    return _IDENTITY_ARCHIVE_CACHE[2] if _IDENTITY_ARCHIVE_CACHE is not None else None


def _find_editable_mesh_shape(mesh_transform: str) -> str:
    """Return the upstream Orig shape if a deformer (like blendShape) is active, else main mesh shape."""
    shapes = cmds.listRelatives(mesh_transform, shapes=True, type="mesh", fullPath=True) or []
    if not shapes:
        raise RuntimeError(f"No mesh shape found on '{mesh_transform}'.")
    for s in shapes:
        if cmds.getAttr(f"{s}.intermediateObject"):
            if cmds.listConnections(s, source=False, destination=True):
                return s
    for s in shapes:
        if not cmds.getAttr(f"{s}.intermediateObject"):
            return s
    return shapes[0]


def _get_mesh_vertex_count(mesh_transform: str) -> int:
    shape = _find_editable_mesh_shape(mesh_transform)
    dag = camera_utils.get_dag_path(shape)
    return int(om2.MFnMesh(dag).numVertices)


def is_reshapable_mesh(mesh_transform: str) -> bool:
    """Return True if `mesh_transform` matches ICT-FaceKit Head or Face Mask topology."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False
    if not os.path.isfile(mesh_presets.ICT_IDENTITY_NPZ):
        return False
    try:
        neutral, _deltas = _get_identity_archive()
        n_v = _get_mesh_vertex_count(mesh_transform)
    except Exception:
        return False

    if cmds.attributeQuery(mesh_presets.SOURCE_VERT_MAP_ATTR, node=mesh_transform, exists=True):
        try:
            raw = cmds.getAttr(f"{mesh_transform}.{mesh_presets.SOURCE_VERT_MAP_ATTR}") or ""
            vmap = json.loads(raw)
            if isinstance(vmap, list) and len(vmap) == n_v and max(vmap) < len(neutral):
                return True
        except Exception:
            pass

    preset_id = ""
    if cmds.attributeQuery(mesh_presets.PRESET_ID_ATTR, node=mesh_transform, exists=True):
        preset_id = str(cmds.getAttr(f"{mesh_transform}.{mesh_presets.PRESET_ID_ATTR}") or "")
    return (preset_id == "ict_vfx_head" or n_v == len(neutral)) and n_v == len(neutral)


def load_identity_basis(mesh_transform: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (V_neutral (N, 3), basis (K, N, 3)) matching `mesh_transform`'s local vertex space."""
    neutral_full, deltas_full = _get_identity_archive()
    n_v = _get_mesh_vertex_count(mesh_transform)

    if cmds.attributeQuery(mesh_presets.SOURCE_VERT_MAP_ATTR, node=mesh_transform, exists=True):
        raw = cmds.getAttr(f"{mesh_transform}.{mesh_presets.SOURCE_VERT_MAP_ATTR}") or ""
        vmap = json.loads(raw)
        if isinstance(vmap, list) and len(vmap) == n_v and max(vmap) < len(neutral_full):
            sub_neutral = neutral_full[vmap].copy()
            bmin = sub_neutral.min(axis=0)
            bmax = sub_neutral.max(axis=0)
            sub_neutral -= 0.5 * (bmin + bmax)
            sub_deltas = deltas_full[:, vmap, :].copy()
            return sub_neutral, sub_deltas

    if n_v != len(neutral_full):
        raise RuntimeError(
            f"Mesh '{mesh_transform}' ({n_v} verts) does not match ICT-FaceKit topology ({len(neutral_full)} verts)."
        )
    return neutral_full.copy(), deltas_full.copy()


def _get_facs_archive() -> Optional[Tuple[List[str], np.ndarray]]:
    global _FACS_ARCHIVE_CACHE
    if _FACS_ARCHIVE_CACHE is not None:
        return _FACS_ARCHIVE_CACHE
    npz_path = mesh_presets.ICT_FACS_NPZ
    if not os.path.isfile(npz_path):
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            t_names = [str(n) for n in data["target_names"].tolist()]
            deltas = np.asarray(data["deltas"], dtype=np.float64)
        _FACS_ARCHIVE_CACHE = (t_names, deltas)
        return _FACS_ARCHIVE_CACHE
    except Exception:
        return None


def load_expression_basis(mesh_transform: str) -> Optional[Tuple[List[str], np.ndarray]]:
    """Return (target_names, exp_deltas (E, N, 3)) matching `mesh_transform`'s vertex layout."""
    arch = _get_facs_archive()
    if arch is None:
        return None
    t_names, deltas_full = arch
    n_v = _get_mesh_vertex_count(mesh_transform)

    if cmds.attributeQuery(mesh_presets.SOURCE_VERT_MAP_ATTR, node=mesh_transform, exists=True):
        try:
            raw = cmds.getAttr(f"{mesh_transform}.{mesh_presets.SOURCE_VERT_MAP_ATTR}") or ""
            vmap = json.loads(raw)
            if isinstance(vmap, list) and len(vmap) == n_v and max(vmap) < deltas_full.shape[1]:
                return list(t_names), deltas_full[:, vmap, :].copy()
        except Exception:
            return None

    if n_v == deltas_full.shape[1]:
        return list(t_names), deltas_full.copy()
    return None


def _ensure_blendshape_node(mesh_transform: str) -> Optional[str]:
    """Return active BlendShape node on `mesh_transform` or attach the 17 FACS targets."""
    from maya_geotracker import face_tracker

    state = state_mod.GeoTrackerState.instance()
    existing = face_tracker.find_blendshape_nodes(mesh_transform)
    if existing:
        bs = existing[0]
        state.blendshape_node = bs
        if not state.blendshape_targets:
            state.blendshape_targets = face_tracker.get_blendshape_targets(bs)
        return bs

    ok, _msg, tgts = face_tracker.create_auto_face_blendshapes(mesh_transform)
    if ok and state.blendshape_node and cmds.objExists(state.blendshape_node):
        state.blendshape_targets = list(tgts)
        return state.blendshape_node
    return None


def _read_frame_expression_weights(bs_node: Optional[str], target_names: List[str], frame: int) -> np.ndarray:
    w = np.zeros(len(target_names), dtype=np.float64)
    if not bs_node or not cmds.objExists(bs_node):
        return w
    for i, t_name in enumerate(target_names):
        plug = f"{bs_node}.{t_name}"
        if cmds.objExists(plug):
            try:
                w[i] = float(np.clip(cmds.getAttr(plug, time=frame), 0.0, 1.0))
            except Exception:
                pass
    return w


def _apply_frame_expression_weights(
    bs_node: Optional[str],
    target_names: List[str],
    weights: np.ndarray,
    frame: int,
    keyframe: bool,
) -> None:
    if not bs_node or not cmds.objExists(bs_node):
        return
    for i, t_name in enumerate(target_names):
        plug = f"{bs_node}.{t_name}"
        if not cmds.objExists(plug):
            continue
        try:
            if not cmds.getAttr(plug, lock=True):
                val = float(np.clip(weights[i], 0.0, 1.0))
                cmds.setAttr(plug, val)
                if keyframe:
                    cmds.setKeyframe(bs_node, attribute=t_name, time=frame, value=val)
        except Exception:
            pass


def _format_top_expressions(
    target_names: List[str], weights: np.ndarray, threshold: float = 0.08, max_items: int = 3
) -> str:
    pairs = [
        (float(weights[i]), target_names[i])
        for i in range(min(len(target_names), len(weights)))
        if float(weights[i]) >= threshold
    ]
    pairs.sort(key=lambda item: item[0], reverse=True)
    if not pairs:
        return ""
    return ", ".join(f"{name}={val:.2f}" for val, name in pairs[:max_items])


def _closest_point_barycentric_on_triangle(
    pt: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> Tuple[float, Tuple[float, float, float]]:
    """Return (squared_distance, (b0, b1, b2)) clamped to triangle ABC."""
    ab = b - a
    ac = c - a
    ap = pt - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.sum((pt - a) ** 2)), (1.0, 0.0, 0.0)

    bp = pt - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return float(np.sum((pt - b) ** 2)), (0.0, 1.0, 0.0)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / max(1e-12, d1 - d3)
        proj = a + v * ab
        return float(np.sum((pt - proj) ** 2)), (1.0 - v, v, 0.0)

    cp = pt - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return float(np.sum((pt - c) ** 2)), (0.0, 0.0, 1.0)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / max(1e-12, d2 - d6)
        proj = a + w * ac
        return float(np.sum((pt - proj) ** 2)), (1.0 - w, 0.0, w)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / max(1e-12, (d4 - d3) + (d5 - d6))
        proj = b + w * (c - b)
        return float(np.sum((pt - proj) ** 2)), (0.0, 1.0 - w, w)

    denom = 1.0 / max(1e-12, va + vb + vc)
    v = vb * denom
    w = vc * denom
    u = 1.0 - v - w
    proj = u * a + v * b + w * c
    return float(np.sum((pt - proj) ** 2)), (float(u), float(v), float(w))


def bind_pins_to_surface(mesh_transform: str, pins: List["state_mod.Pin"]) -> None:
    """Bind any unbound Pins to exact surface triangle vertices & barycentric weights."""
    if not pins:
        return
    unbound = [p for p in pins if p.tri_verts is None or p.tri_bary is None]
    if not unbound:
        return

    dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(dag)
    verts_np = np.asarray(fn_mesh.getPoints(om2.MSpace.kObject), dtype=np.float64)[:, :3]

    for pin in unbound:
        mp = om2.MPoint(pin.local_pos[0], pin.local_pos[1], pin.local_pos[2])
        closest_pt, poly_id = fn_mesh.getClosestPoint(mp, om2.MSpace.kObject)
        pt_np = np.array([closest_pt.x, closest_pt.y, closest_pt.z], dtype=np.float64)

        poly_verts = list(fn_mesh.getPolygonVertices(poly_id))
        n_tris = max(1, len(poly_verts) - 2)
        best_d2 = float("inf")
        best_tri = (poly_verts[0], poly_verts[1], poly_verts[2])
        best_bary = (1.0, 0.0, 0.0)

        for t_idx in range(n_tris):
            v0, v1, v2 = fn_mesh.getPolygonTriangleVertices(poly_id, t_idx)
            d2, bary = _closest_point_barycentric_on_triangle(
                pt_np, verts_np[v0], verts_np[v1], verts_np[v2]
            )
            if d2 < best_d2:
                best_d2 = d2
                best_tri = (int(v0), int(v1), int(v2))
                best_bary = bary

        pin.tri_verts = best_tri
        pin.tri_bary = best_bary


def sync_pins_to_evaluated_mesh(mesh_transform: str) -> None:
    """Refresh Pin `local_pos` to match current evaluated (Identity + BlendShape) vertex positions."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return
    try:
        dag = camera_utils.get_mesh_shape_dag(mesh_transform)
        fn_eval = om2.MFnMesh(dag)
        V_eval = np.asarray(fn_eval.getPoints(om2.MSpace.kObject), dtype=np.float64)[:, :3]
    except Exception:
        return

    n_verts = len(V_eval)
    if n_verts == 0:
        return
    state = state_mod.GeoTrackerState.instance()
    for pin in state.pins:
        if pin.tri_verts is not None and pin.tri_bary is not None:
            v0, v1, v2 = pin.tri_verts
            b0, b1, b2 = pin.tri_bary
            if 0 <= v0 < n_verts and 0 <= v1 < n_verts and 0 <= v2 < n_verts:
                p_new = b0 * V_eval[v0] + b1 * V_eval[v1] + b2 * V_eval[v2]
                pin.local_pos = (float(p_new[0]), float(p_new[1]), float(p_new[2]))


def apply_identity_coeffs(
    mesh_transform: str,
    coeffs: List[float],
    update_pins: bool = True,
) -> bool:
    """Apply PCA identity coefficients `coeffs` onto `mesh_transform` (deformer-safe)."""
    if not is_reshapable_mesh(mesh_transform):
        return False
    V_neutral, basis = load_identity_basis(mesh_transform)
    k_cnt = basis.shape[0]

    beta = np.zeros(k_cnt, dtype=np.float64)
    if coeffs is not None and len(coeffs) > 0:
        n_copy = min(k_cnt, len(coeffs))
        beta[:n_copy] = np.asarray(coeffs[:n_copy], dtype=np.float64)

    V_new = V_neutral + np.tensordot(beta, basis, axes=(0, 0))

    shape = _find_editable_mesh_shape(mesh_transform)
    dag = camera_utils.get_dag_path(shape)
    fn_mesh = om2.MFnMesh(dag)
    mp_arr = om2.MPointArray([om2.MPoint(float(p[0]), float(p[1]), float(p[2])) for p in V_new])
    fn_mesh.setPoints(mp_arr, om2.MSpace.kObject)
    try:
        fn_mesh.updateSurface()
    except Exception:
        pass
    try:
        cmds.dgdirty(mesh_transform)
    except Exception:
        pass

    if update_pins:
        sync_pins_to_evaluated_mesh(mesh_transform)

    return True


def solve_reshape_from_pins(
    multi_frame: bool = True,
    rigidity: Optional[float] = None,
    keyframe: bool = True,
    fit_expressions: Optional[bool] = None,
) -> Tuple[bool, float, str]:
    """Jointly optimize 6-DoF pose(s), 3DMM identity shape, and optional FACS expressions from Pins."""
    state = state_mod.GeoTrackerState.instance()
    mesh = state.mesh_transform
    cam = state.camera_transform

    if not mesh or not cmds.objExists(mesh) or not cam or not cmds.objExists(cam):
        return False, 0.0, "Select a valid Target Mesh and Camera first."
    if not is_reshapable_mesh(mesh):
        return False, 0.0, "Reshape Face supports 'Head (VFX Clean)' and 'Face Mask (VFX Front)' presets."

    V_neutral, basis = load_identity_basis(mesh)
    k_cnt = basis.shape[0]
    bind_pins_to_surface(mesh, state.pins)

    use_expr = bool(state.reshape_fit_expressions) if fit_expressions is None else bool(fit_expressions)
    exp_loaded = load_expression_basis(mesh) if use_expr else None
    exp_names: List[str] = []
    e_cnt = 0
    if exp_loaded is not None:
        exp_names, exp_basis = exp_loaded
        e_cnt = len(exp_names)
    else:
        exp_basis = None

    cur_f = state.current_frame()
    if multi_frame:
        pinned = state.get_pinned_frames()
        selected_frames = [
            f for f in pinned
            if len([p for p in state.pins if p.pin_id in state.targets_by_frame.get(f, {})]) >= 2
        ]
        if not selected_frames:
            selected_frames = [cur_f]
    else:
        selected_frames = [cur_f]

    # Validate pin count
    total_obs = sum(
        len([p for p in state.pins if p.pin_id in state.targets_by_frame.get(f, {})])
        for f in selected_frames
    )
    if total_obs < 4:
        return False, 0.0, "Place at least 4 Pins (across 1 or more angles) to Reshape Face."

    scale = camera_utils.get_mesh_scale(mesh)
    dist_coeffs = camera_utils.get_dist_coeffs(state.lens_k1, state.lens_k2)
    has_dist = dist_coeffs is not None
    k1 = float(dist_coeffs[0]) if has_dist else 0.0
    k2 = float(dist_coeffs[1]) if has_dist else 0.0

    # Precompute scaled neutral positions, PCA shape basis & optional FACS expression deltas per pin
    pin_id_to_idx = {p.pin_id: i for i, p in enumerate(state.pins)}
    p0_pins = np.zeros((len(state.pins), 3), dtype=np.float64)
    d_pins = np.zeros((len(state.pins), k_cnt, 3), dtype=np.float64)
    e_pins = np.zeros((len(state.pins), e_cnt, 3), dtype=np.float64) if e_cnt > 0 else None
    n_verts_id = len(V_neutral)
    for i, pin in enumerate(state.pins):
        if pin.tri_verts is not None and pin.tri_bary is not None:
            v0, v1, v2 = pin.tri_verts
            b0, b1, b2 = pin.tri_bary
            if 0 <= v0 < n_verts_id and 0 <= v1 < n_verts_id and 0 <= v2 < n_verts_id:
                p0_pins[i] = (b0 * V_neutral[v0] + b1 * V_neutral[v1] + b2 * V_neutral[v2]) * scale
                d_pins[i] = (b0 * basis[:, v0] + b1 * basis[:, v1] + b2 * basis[:, v2]) * scale
                if e_pins is not None and exp_basis is not None:
                    e_pins[i] = (b0 * exp_basis[:, v0] + b1 * exp_basis[:, v1] + b2 * exp_basis[:, v2]) * scale
                continue
        p0_pins[i] = np.array(pin.local_pos, dtype=np.float64) * scale

    from maya_geotracker import face_tracker
    existing_bs_list = face_tracker.find_blendshape_nodes(mesh)
    existing_bs = existing_bs_list[0] if existing_bs_list else None

    view = camera_utils.get_view_for_camera(cam)
    K_view, _w, _h = camera_utils.get_viewport_intrinsics(view)

    # Snapshot initial pose, expressions & pin observations for each selected frame
    frame_data = []
    orig_t = cmds.currentTime(query=True)
    try:
        for f in selected_frames:
            if f != state.current_frame():
                cmds.currentTime(f, edit=True)
            tmap = state.targets_by_frame.get(f, {})
            active_pins = [p for p in state.pins if p.pin_id in tmap]
            if not active_pins:
                continue
            p_indices = np.array([pin_id_to_idx[p.pin_id] for p in active_pins], dtype=np.int32)
            obs_uv = np.array(
                [camera_utils.ray_to_cv_pixel(*tmap[p.pin_id], K_view) for p in active_pins],
                dtype=np.float64,
            )
            R_init, t_init = camera_utils.get_object_to_cv_cam(mesh, cam)
            rv_init, _ = cv2.Rodrigues(R_init)
            alpha0 = _read_frame_expression_weights(existing_bs, exp_names, f) if e_cnt > 0 else np.empty(0, dtype=np.float64)
            frame_data.append({
                "frame": f,
                "active_pins": active_pins,
                "p_indices": p_indices,
                "obs_uv": obs_uv,
                "K": K_view.copy(),
                "rvec0": rv_init.reshape(3),
                "tvec0": t_init.reshape(3),
                "alpha0": alpha0,
            })
    finally:
        cmds.currentTime(orig_t, edit=True)

    if not frame_data:
        return False, 0.0, "No active Pin targets found on selected frames."

    rig_val = float(rigidity) if rigidity is not None else float(state.reshape_rigidity)
    prior_w = rig_val * math.sqrt(max(1, len(frame_data)))
    exp_prior_w = 1.25

    beta0 = np.zeros(k_cnt, dtype=np.float64)
    if state.identity_coeffs:
        n_copy = min(k_cnt, len(state.identity_coeffs))
        beta0[:n_copy] = np.clip(state.identity_coeffs[:n_copy], -3.0, 3.0)

    n_frames = len(frame_data)
    pose_dim = n_frames * 6
    id_end = pose_dim + k_cnt
    alpha_inits = [fd["alpha0"] for fd in frame_data] if e_cnt > 0 else []
    x0 = np.concatenate(
        [np.concatenate([fd["rvec0"], fd["tvec0"]]) for fd in frame_data] + [beta0] + alpha_inits
    )
    lb = np.full_like(x0, -np.inf)
    ub = np.full_like(x0, np.inf)
    lb[pose_dim:id_end] = -3.0
    ub[pose_dim:id_end] = 3.0
    if e_cnt > 0:
        lb[id_end:] = 0.0
        ub[id_end:] = 1.0

    def residuals(params: np.ndarray) -> np.ndarray:
        beta = params[pose_dim:id_end]
        res_parts = []
        P_id_all = p0_pins + np.einsum("k,pkc->pc", beta, d_pins)

        for m, fd in enumerate(frame_data):
            rv = params[m * 6: m * 6 + 3]
            tv = params[m * 6 + 3: m * 6 + 6]
            R_m, _ = cv2.Rodrigues(rv.reshape(3, 1))
            p_idx = fd["p_indices"]
            P_sub = P_id_all[p_idx]
            if e_cnt > 0 and e_pins is not None:
                a_start = id_end + m * e_cnt
                alpha_m = params[a_start: a_start + e_cnt]
                P_sub = P_sub + np.einsum("e,pec->pc", alpha_m, e_pins[p_idx])
                res_parts.append(alpha_m * exp_prior_w)
            P_cv = (P_sub @ R_m.T) + tv.reshape(1, 3)
            z = np.maximum(P_cv[:, 2], 1e-4)
            xn = P_cv[:, 0] / z
            yn = P_cv[:, 1] / z
            if has_dist:
                r2 = xn * xn + yn * yn
                rad = 1.0 + k1 * r2 + k2 * r2 * r2
                xn = xn * rad
                yn = yn * rad
            K_m = fd["K"]
            u_hat = K_m[0, 0] * xn + K_m[0, 2]
            v_hat = K_m[1, 1] * yn + K_m[1, 2]
            obs = fd["obs_uv"]
            diff = np.empty(len(obs) * 2, dtype=np.float64)
            diff[0::2] = u_hat - obs[:, 0]
            diff[1::2] = v_hat - obs[:, 1]
            res_parts.append(diff)

        res_parts.append(beta * prior_w)
        return np.concatenate(res_parts)

    if multi_frame:
        state.push_undo()

    sol = least_squares(
        residuals,
        x0,
        bounds=(lb, ub),
        method="trf",
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=65 if (multi_frame or e_cnt > 0) else 25,
    )

    beta_new = np.clip(sol.x[pose_dim:id_end], -3.0, 3.0)
    state.identity_coeffs = [float(v) for v in beta_new]
    apply_identity_coeffs(mesh, state.identity_coeffs, update_pins=False)

    solved_alphas: List[np.ndarray] = []
    if e_cnt > 0:
        for m in range(n_frames):
            a_start = id_end + m * e_cnt
            solved_alphas.append(np.clip(sol.x[a_start: a_start + e_cnt], 0.0, 1.0))

    max_alpha = float(max((float(np.max(a)) for a in solved_alphas), default=0.0))
    bs_node_active = existing_bs
    if e_cnt > 0 and (existing_bs is not None or max_alpha > 0.05):
        bs_node_active = _ensure_blendshape_node(mesh)

    # Apply solved poses & expressions back to every frame (keeping original currentTime at end)
    P_id_new = p0_pins + np.einsum("k,pkc->pc", beta_new, d_pins)
    cur_mean_err = 0.0
    cur_expr_summary = ""
    all_errs: List[float] = []
    try:
        for m, fd in enumerate(frame_data):
            f_num = fd["frame"]
            if f_num != state.current_frame():
                cmds.currentTime(f_num, edit=True)
            do_key = bool(keyframe or state.auto_keyframe)
            if e_cnt > 0 and bs_node_active:
                _apply_frame_expression_weights(bs_node_active, exp_names, solved_alphas[m], f_num, do_key)

            rv = sol.x[m * 6: m * 6 + 3]
            tv = sol.x[m * 6 + 3: m * 6 + 6].reshape(3, 1)
            R_m, _ = cv2.Rodrigues(rv.reshape(3, 1))
            animated_node = camera_utils.apply_cv_pose(
                mesh, cam, R_m, tv, track_mode=state.track_mode
            )
            if do_key:
                attrs = ["tx", "ty", "tz", "rx", "ry", "rz"]
                cmds.setKeyframe(animated_node, attribute=attrs)
                try:
                    cmds.keyframe(
                        animated_node,
                        attribute=attrs,
                        time=(f_num, f_num),
                        edit=True,
                        tickDrawSpecial=True,
                    )
                except Exception:
                    pass

            p_idx = fd["p_indices"]
            P_f = P_id_new[p_idx]
            if e_cnt > 0 and e_pins is not None:
                P_f = P_f + np.einsum("e,pec->pc", solved_alphas[m], e_pins[p_idx])
            proj, _ = cv2.projectPoints(P_f, rv.reshape(3, 1), tv, fd["K"], dist_coeffs)
            errs = np.linalg.norm(proj.reshape(-1, 2) - fd["obs_uv"], axis=1)
            all_errs.extend(errs.tolist())
            if f_num == cur_f:
                for pin, err in zip(fd["active_pins"], errs):
                    pin.error_px = float(err)
                cur_mean_err = float(np.mean(errs)) if len(errs) else 0.0
                if e_cnt > 0:
                    cur_expr_summary = _format_top_expressions(exp_names, solved_alphas[m])
    finally:
        if state.current_frame() != cur_f:
            cmds.currentTime(cur_f, edit=True)

    sync_pins_to_evaluated_mesh(mesh)
    overall_err = float(np.mean(all_errs)) if all_errs else cur_mean_err
    state.last_mean_error = cur_mean_err if cur_mean_err > 0.0 else overall_err
    beta_norm = float(np.linalg.norm(beta_new))
    if not cur_expr_summary and solved_alphas:
        cur_expr_summary = _format_top_expressions(exp_names, solved_alphas[0])
    expr_suffix = f" | Expr: {cur_expr_summary}" if cur_expr_summary else ""
    msg = (
        f"Reshaped '{mesh}' across {n_frames} frame(s) ({total_obs} pins) | "
        f"Err: {overall_err:.2f} px | Shape ||b||={beta_norm:.2f}{expr_suffix}"
    )
    state.last_status = msg
    state.save_to_scene()
    state.notify()
    return True, overall_err, msg


def reset_face_shape(mesh_transform: str) -> Tuple[bool, str]:
    """Restore neutral ICT-FaceKit identity shape (beta = 0) while preserving topology and Pins."""
    if not is_reshapable_mesh(mesh_transform):
        return False, "Active mesh is not a reshapable ICT-FaceKit Head or Face Mask."

    state = state_mod.GeoTrackerState.instance()
    state.push_undo()
    bind_pins_to_surface(mesh_transform, state.pins)
    state.identity_coeffs = []
    apply_identity_coeffs(mesh_transform, [], update_pins=True)
    state.last_status = f"Reset '{mesh_transform}' back to neutral ICT-FaceKit shape."
    state.save_to_scene()
    state.notify()
    return True, state.last_status


# ---------------------------------------------------------------------------
# 1-Click Neural Auto-Reshape (YuNet + PFLD 68-Landmark 3DMM Solver)
# ---------------------------------------------------------------------------

def _get_pfld_net():
    global _PFLD_NET_CACHE
    if _PFLD_NET_CACHE is not None:
        return _PFLD_NET_CACHE
    if not os.path.isfile(mesh_presets.PFLD_ONNX):
        return None
    net = cv2.dnn.readNetFromONNX(mesh_presets.PFLD_ONNX)
    _PFLD_NET_CACHE = net
    return net


def get_mesh_68_landmark_indices(mesh_transform: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (lm_slot_indices (M,), mesh_vert_indices (M,)) for ICT Head or Face Mask."""
    lm68_full = _get_lm68_ids_full()
    if lm68_full is None or len(lm68_full) != 68:
        raise RuntimeError("Missing 68-landmark vertex map in ict_vfx_head_identity.npz.")

    n_v = _get_mesh_vertex_count(mesh_transform)
    if cmds.attributeQuery(mesh_presets.SOURCE_VERT_MAP_ATTR, node=mesh_transform, exists=True):
        raw = cmds.getAttr(f"{mesh_transform}.{mesh_presets.SOURCE_VERT_MAP_ATTR}") or ""
        vmap = json.loads(raw)
        if isinstance(vmap, list) and len(vmap) == n_v:
            orig_to_sub = {int(ov): int(nv) for nv, ov in enumerate(vmap)}
            slots = []
            m_verts = []
            for slot_idx, orig_vid in enumerate(lm68_full):
                sub_vid = orig_to_sub.get(int(orig_vid))
                if sub_vid is not None:
                    slots.append(slot_idx)
                    m_verts.append(sub_vid)
            return np.array(slots, dtype=np.int32), np.array(m_verts, dtype=np.int32)

    return np.arange(68, dtype=np.int32), lm68_full.astype(np.int32)


def detect_68_landmarks_2d(
    bgr_img: np.ndarray,
) -> Optional[Tuple[Tuple[int, int, int, int], np.ndarray, np.ndarray]]:
    """Detect face via YuNet and extract 68 Multi-PIE 2D landmarks via PFLD ONNX."""
    from maya_geotracker import face_align

    yh = face_align._detect_face_yunet(bgr_img)
    if yh is None:
        return None
    bbox, lm5_2d, _score = yh
    net = _get_pfld_net()
    if net is None:
        return None

    bx, by, bw, bh = bbox
    side = max(16, int(round(max(bw, bh) * 1.25)))
    cx = int(round(bx + bw * 0.5))
    cy = int(round(by + bh * 0.54))
    x0, y0 = cx - side // 2, cy - side // 2
    x1, y1 = x0 + side, y0 + side

    img_h, img_w = bgr_img.shape[:2]
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - img_w)
    pad_b = max(0, y1 - img_h)
    crop = bgr_img[max(0, y0):min(img_h, y1), max(0, x0):min(img_w, x1)]
    if crop.size == 0:
        return None
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)

    # Gently brighten very dark chiaroscuro crops for stable jawline/brow prediction
    if float(np.mean(crop)) < 50.0:
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
        crop_in = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    else:
        crop_in = crop

    blob = cv2.dnn.blobFromImage(
        crop_in, scalefactor=1.0 / 255.0, size=(112, 112), mean=(0, 0, 0), swapRB=True, crop=False
    )
    net.setInput(blob)
    out_names = net.getUnconnectedOutLayersNames()
    # Select the 196-element (98*2) or 136-element (68*2) coordinate output layer
    outs = net.forward(out_names)
    coord_arr = min(outs, key=lambda a: abs(a.size - 196) if a.size in (136, 196) else 10**9).flatten()

    pts_norm = coord_arr.reshape(-1, 2).astype(np.float64)
    if len(pts_norm) == 98:
        pts68_norm = pts_norm[_WFLW_98_TO_IBUG_68]
    else:
        pts68_norm = pts_norm[:68]

    pts68_img = np.column_stack([
        float(x0) + pts68_norm[:, 0] * float(side),
        float(y0) + pts68_norm[:, 1] * float(side),
    ])
    return bbox, pts68_img, lm5_2d


def auto_reshape_from_footage(
    frames: Optional[List[int]] = None,
    rigidity: Optional[float] = None,
    keyframe: bool = True,
    fit_expressions: Optional[bool] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[bool, float, str]:
    """1-Click Auto-Reshape: detect 68 landmarks and jointly solve 3DMM identity + FACS expressions."""
    from maya_geotracker import face_align, face_tracker

    state = state_mod.GeoTrackerState.instance()
    mesh = state.mesh_transform
    cam = state.camera_transform

    if not mesh or not cmds.objExists(mesh) or not cam or not cmds.objExists(cam):
        return False, 0.0, "Select a valid Target Mesh and Camera first."
    if not is_reshapable_mesh(mesh):
        return False, 0.0, "Auto-Reshape supports 'Head (VFX Clean)' and 'Face Mask (VFX Front)' presets."
    if _get_pfld_net() is None:
        return False, 0.0, "Missing 68-landmark ONNX model (assets/pfld_landmarks.onnx)."

    img_plane = tracker.get_camera_image_plane(cam)
    if not img_plane:
        return False, 0.0, f"No Image Plane found on camera '{cam}'."

    cur_f = state.current_frame()
    target_frames = [int(f) for f in frames] if frames else [cur_f]

    V_neutral, basis = load_identity_basis(mesh)
    lm_slots, mesh_vids = get_mesh_68_landmark_indices(mesh)
    if len(lm_slots) < 12:
        return False, 0.0, "Too few facial landmarks mapped on this mesh."

    k_cnt = basis.shape[0]
    scale = camera_utils.get_mesh_scale(mesh)
    p0_lm = V_neutral[mesh_vids] * scale           # (M, 3)
    d_lm = basis[:, mesh_vids, :] * scale          # (K, M, 3)
    d_lm = np.transpose(d_lm, (1, 0, 2))           # (M, K, 3)

    use_expr = bool(state.reshape_fit_expressions) if fit_expressions is None else bool(fit_expressions)
    exp_loaded = load_expression_basis(mesh) if use_expr else None
    exp_names: List[str] = []
    e_cnt = 0
    e_lm = None
    if exp_loaded is not None:
        exp_names, exp_basis = exp_loaded
        e_cnt = len(exp_names)
        e_lm = np.transpose(exp_basis[:, mesh_vids, :] * scale, (1, 0, 2))  # (M, E, 3)

    # Landmark weights: boost eyes & outer/inner lips when expression fitting is enabled
    w_full = np.ones(68, dtype=np.float64)
    w_full[0:17] = 0.55
    if e_cnt > 0:
        w_full[36:60] = 1.30
        w_full[60:68] = 1.10
    else:
        w_full[60:68] = 0.40
    lm_w = w_full[lm_slots]

    dist_coeffs = camera_utils.get_dist_coeffs(state.lens_k1, state.lens_k2)
    has_dist = dist_coeffs is not None
    k1 = float(dist_coeffs[0]) if has_dist else 0.0
    k2 = float(dist_coeffs[1]) if has_dist else 0.0
    obj_5_init = face_align._get_mesh_5_landmarks_3d(mesh) * scale
    existing_bs_list = face_tracker.find_blendshape_nodes(mesh)
    existing_bs = existing_bs_list[0] if existing_bs_list else None

    frame_obs = []
    for idx_f, f_num in enumerate(target_frames):
        if progress_cb:
            progress_cb(idx_f, len(target_frames) + 1, f"Detecting 68 landmarks on F{f_num}...")
        img_path = tracker.resolve_image_path_for_frame(img_plane, f_num)
        if not img_path:
            continue
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        det = detect_68_landmarks_2d(bgr)
        if det is None:
            continue
        _bbox, lm68_2d, lm5_2d = det
        img_h, img_w = bgr.shape[:2]
        K_f = tracker.get_image_plate_intrinsics(cam, img_w, img_h)

        # Robust front-facing initial pose from 5 YuNet landmarks
        pnp_5 = face_align._solve_pnp_from_5_landmarks(obj_5_init, lm5_2d, K_f, dist_coeffs)
        if pnp_5 is None:
            continue
        R_0, t_0, _err5 = pnp_5
        rv_0, _ = cv2.Rodrigues(R_0)
        alpha0 = _read_frame_expression_weights(existing_bs, exp_names, f_num) if e_cnt > 0 else np.empty(0, dtype=np.float64)
        frame_obs.append({
            "frame": f_num,
            "obs_uv": lm68_2d[lm_slots],
            "K": K_f,
            "rvec0": rv_0.reshape(3),
            "tvec0": t_0.reshape(3),
            "alpha0": alpha0,
        })

    if not frame_obs:
        return False, 0.0, "No face detected in the selected frame(s) for Auto-Reshape."

    if progress_cb:
        progress_cb(len(target_frames), len(target_frames) + 1, f"Fitting 3DMM shape & expressions across {len(frame_obs)} frame(s)...")

    rig_val = float(rigidity) if rigidity is not None else float(state.reshape_rigidity)
    prior_w = rig_val * math.sqrt(float(len(frame_obs))) * 3.0
    exp_prior_w = 2.2

    beta0 = np.zeros(k_cnt, dtype=np.float64)
    if state.identity_coeffs:
        n_copy = min(k_cnt, len(state.identity_coeffs))
        beta0[:n_copy] = np.clip(state.identity_coeffs[:n_copy], -3.0, 3.0)

    n_frames = len(frame_obs)
    pose_dim = n_frames * 6
    id_end = pose_dim + k_cnt
    alpha_inits = [fd["alpha0"] for fd in frame_obs] if e_cnt > 0 else []
    x0 = np.concatenate(
        [np.concatenate([fd["rvec0"], fd["tvec0"]]) for fd in frame_obs] + [beta0] + alpha_inits
    )
    lb = np.full_like(x0, -np.inf)
    ub = np.full_like(x0, np.inf)
    lb[pose_dim:id_end] = -3.0
    ub[pose_dim:id_end] = 3.0
    if e_cnt > 0:
        lb[id_end:] = 0.0
        ub[id_end:] = 1.0

    def residuals(params: np.ndarray) -> np.ndarray:
        beta = params[pose_dim:id_end]
        P_id_lm = p0_lm + np.einsum("k,mkc->mc", beta, d_lm)
        parts = []
        for m, fd in enumerate(frame_obs):
            rv = params[m * 6: m * 6 + 3]
            tv = params[m * 6 + 3: m * 6 + 6]
            R_m, _ = cv2.Rodrigues(rv.reshape(3, 1))
            P_lm = P_id_lm
            if e_cnt > 0 and e_lm is not None:
                a_start = id_end + m * e_cnt
                alpha_m = params[a_start: a_start + e_cnt]
                P_lm = P_lm + np.einsum("e,mec->mc", alpha_m, e_lm)
                parts.append(alpha_m * exp_prior_w)
            P_cv = (P_lm @ R_m.T) + tv.reshape(1, 3)
            z = np.maximum(P_cv[:, 2], 1e-4)
            xn = P_cv[:, 0] / z
            yn = P_cv[:, 1] / z
            if has_dist:
                r2 = xn * xn + yn * yn
                rad = 1.0 + k1 * r2 + k2 * r2 * r2
                xn = xn * rad
                yn = yn * rad
            K_m = fd["K"]
            u_hat = K_m[0, 0] * xn + K_m[0, 2]
            v_hat = K_m[1, 1] * yn + K_m[1, 2]
            obs = fd["obs_uv"]
            diff = np.empty(len(obs) * 2, dtype=np.float64)
            diff[0::2] = (u_hat - obs[:, 0]) * lm_w
            diff[1::2] = (v_hat - obs[:, 1]) * lm_w
            parts.append(diff)

        parts.append(beta * prior_w)
        return np.concatenate(parts)

    sol = least_squares(
        residuals,
        x0,
        bounds=(lb, ub),
        method="trf",
        loss="soft_l1",
        f_scale=4.0,
        max_nfev=75 if e_cnt > 0 else 60,
    )

    state.push_undo()
    bind_pins_to_surface(mesh, state.pins)
    beta_new = np.clip(sol.x[pose_dim:id_end], -3.0, 3.0)
    state.identity_coeffs = [float(v) for v in beta_new]
    apply_identity_coeffs(mesh, state.identity_coeffs, update_pins=False)

    solved_alphas: List[np.ndarray] = []
    if e_cnt > 0:
        for m in range(n_frames):
            a_start = id_end + m * e_cnt
            solved_alphas.append(np.clip(sol.x[a_start: a_start + e_cnt], 0.0, 1.0))

    max_alpha = float(max((float(np.max(a)) for a in solved_alphas), default=0.0))
    bs_node_active = existing_bs
    if e_cnt > 0 and (existing_bs is not None or max_alpha > 0.05):
        bs_node_active = _ensure_blendshape_node(mesh)

    # Apply pose & expression at current frame (if detected) or first detected frame
    apply_m = 0
    for m, fd in enumerate(frame_obs):
        if fd["frame"] == cur_f:
            apply_m = m
            break
    fd_apply = frame_obs[apply_m]
    do_key = bool(keyframe or state.auto_keyframe)

    if e_cnt > 0 and bs_node_active:
        if do_key and n_frames > 1:
            for m, fd in enumerate(frame_obs):
                if fd["frame"] != state.current_frame():
                    cmds.currentTime(fd["frame"], edit=True)
                _apply_frame_expression_weights(bs_node_active, exp_names, solved_alphas[m], fd["frame"], True)
        if fd_apply["frame"] != state.current_frame():
            cmds.currentTime(fd_apply["frame"], edit=True)
        _apply_frame_expression_weights(bs_node_active, exp_names, solved_alphas[apply_m], fd_apply["frame"], do_key)

    rv_a = sol.x[apply_m * 6: apply_m * 6 + 3]
    tv_a = sol.x[apply_m * 6 + 3: apply_m * 6 + 6].reshape(3, 1)
    R_a, _ = cv2.Rodrigues(rv_a.reshape(3, 1))
    if fd_apply["frame"] != state.current_frame():
        cmds.currentTime(fd_apply["frame"], edit=True)
    animated_node = camera_utils.apply_cv_pose(mesh, cam, R_a, tv_a, track_mode=state.track_mode)
    if do_key:
        cmds.setKeyframe(animated_node, attribute=["tx", "ty", "tz", "rx", "ry", "rz"])
    if state.current_frame() != cur_f:
        cmds.currentTime(cur_f, edit=True)

    sync_pins_to_evaluated_mesh(mesh)

    # Measure unweighted mean pixel error across sampled frames
    P_id_final = p0_lm + np.einsum("k,mkc->mc", beta_new, d_lm)
    all_errs: List[float] = []
    for m, fd in enumerate(frame_obs):
        P_final = P_id_final
        if e_cnt > 0 and e_lm is not None:
            P_final = P_final + np.einsum("e,mec->mc", solved_alphas[m], e_lm)
        rv_m = sol.x[m * 6: m * 6 + 3].reshape(3, 1)
        tv_m = sol.x[m * 6 + 3: m * 6 + 6].reshape(3, 1)
        proj, _ = cv2.projectPoints(P_final, rv_m, tv_m, fd["K"], dist_coeffs)
        errs = np.linalg.norm(proj.reshape(-1, 2) - fd["obs_uv"], axis=1)
        all_errs.extend(errs.tolist())

    mean_err = float(np.mean(all_errs)) if all_errs else 0.0
    beta_norm = float(np.linalg.norm(beta_new))
    expr_summary = _format_top_expressions(exp_names, solved_alphas[apply_m]) if solved_alphas else ""
    expr_suffix = f" | Expr: {expr_summary}" if expr_summary else ""
    if progress_cb:
        progress_cb(len(target_frames) + 1, len(target_frames) + 1, "Auto-Reshape done!")
    try:
        omui2.M3dView.active3dView().refresh(False, True)
    except Exception:
        pass

    msg = (
        f"Auto-Reshaped '{mesh}' ({len(frame_obs)} frame(s), {len(lm_slots)} landmarks) | "
        f"Err: {mean_err:.1f} px | Shape ||b||={beta_norm:.2f}{expr_suffix}"
    )
    state.last_status = msg
    state.save_to_scene()
    state.notify()
    return True, mean_err, msg
