"""KeenTools FaceBuilder-style 3DMM Reshape Face Solver (ICT-FaceKit PCA Identity Fitting)."""

import json
import math
import os
from typing import List, Optional, Tuple

import numpy as np
import cv2
from scipy.optimize import least_squares

import maya.cmds as cmds
import maya.api.OpenMaya as om2

import maya_geotracker.state as state_mod
from maya_geotracker import camera_utils, mesh_presets


# Cached raw archive: (neutral_verts (N_full, 3) float64, deltas (K, N_full, 3) float64)
_IDENTITY_ARCHIVE_CACHE: Optional[Tuple[np.ndarray, np.ndarray]] = None


def _get_identity_archive() -> Tuple[np.ndarray, np.ndarray]:
    global _IDENTITY_ARCHIVE_CACHE
    if _IDENTITY_ARCHIVE_CACHE is not None:
        return _IDENTITY_ARCHIVE_CACHE
    npz_path = mesh_presets.ICT_IDENTITY_NPZ
    if not os.path.isfile(npz_path):
        raise RuntimeError(f"Missing identity basis file: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as data:
        neutral = np.asarray(data["neutral_verts"], dtype=np.float64)
        deltas = np.asarray(data["deltas"], dtype=np.float64)
    _IDENTITY_ARCHIVE_CACHE = (neutral, deltas)
    return _IDENTITY_ARCHIVE_CACHE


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

    shape = _find_editable_mesh_shape(mesh_transform)
    dag = camera_utils.get_dag_path(shape)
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
        state = state_mod.GeoTrackerState.instance()
        for pin in state.pins:
            if pin.tri_verts is not None and pin.tri_bary is not None:
                v0, v1, v2 = pin.tri_verts
                b0, b1, b2 = pin.tri_bary
                p_new = b0 * V_new[v0] + b1 * V_new[v1] + b2 * V_new[v2]
                pin.local_pos = (float(p_new[0]), float(p_new[1]), float(p_new[2]))

    return True


def solve_reshape_from_pins(
    multi_frame: bool = True,
    rigidity: Optional[float] = None,
    keyframe: bool = True,
) -> Tuple[bool, float, str]:
    """Jointly optimize 6-DoF pose(s) and 3DMM facial identity shape from pinned landmarks."""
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

    # Precompute scaled neutral positions & PCA shape basis per pin
    pin_id_to_idx = {p.pin_id: i for i, p in enumerate(state.pins)}
    p0_pins = np.zeros((len(state.pins), 3), dtype=np.float64)
    d_pins = np.zeros((len(state.pins), k_cnt, 3), dtype=np.float64)
    for i, pin in enumerate(state.pins):
        if pin.tri_verts is not None and pin.tri_bary is not None:
            v0, v1, v2 = pin.tri_verts
            b0, b1, b2 = pin.tri_bary
            p0_pins[i] = (b0 * V_neutral[v0] + b1 * V_neutral[v1] + b2 * V_neutral[v2]) * scale
            d_pins[i] = (b0 * basis[:, v0] + b1 * basis[:, v1] + b2 * basis[:, v2]) * scale
        else:
            p0_pins[i] = np.array(pin.local_pos, dtype=np.float64) * scale

    view = camera_utils.get_view_for_camera(cam)
    K_view, _w, _h = camera_utils.get_viewport_intrinsics(view)

    # Snapshot initial pose & pin observations for each selected frame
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
            frame_data.append({
                "frame": f,
                "active_pins": active_pins,
                "p_indices": p_indices,
                "obs_uv": obs_uv,
                "K": K_view.copy(),
                "rvec0": rv_init.reshape(3),
                "tvec0": t_init.reshape(3),
            })
    finally:
        cmds.currentTime(orig_t, edit=True)

    if not frame_data:
        return False, 0.0, "No active Pin targets found on selected frames."

    rig_val = float(rigidity) if rigidity is not None else float(state.reshape_rigidity)
    prior_w = rig_val * math.sqrt(max(1, len(frame_data)))

    beta0 = np.zeros(k_cnt, dtype=np.float64)
    if state.identity_coeffs:
        n_copy = min(k_cnt, len(state.identity_coeffs))
        beta0[:n_copy] = np.clip(state.identity_coeffs[:n_copy], -3.0, 3.0)

    n_frames = len(frame_data)
    pose_dim = n_frames * 6
    x0 = np.concatenate(
        [np.concatenate([fd["rvec0"], fd["tvec0"]]) for fd in frame_data] + [beta0]
    )
    lb = np.full_like(x0, -np.inf)
    ub = np.full_like(x0, np.inf)
    lb[pose_dim:] = -3.0
    ub[pose_dim:] = 3.0

    def residuals(params: np.ndarray) -> np.ndarray:
        beta = params[pose_dim:]
        res_parts = []
        # Compute 3D local positions of ALL pins once per evaluation: (P, 3)
        P_all = p0_pins + np.einsum("k,pkc->pc", beta, d_pins)

        for m, fd in enumerate(frame_data):
            rv = params[m * 6: m * 6 + 3]
            tv = params[m * 6 + 3: m * 6 + 6]
            R_m, _ = cv2.Rodrigues(rv.reshape(3, 1))
            P_sub = P_all[fd["p_indices"]]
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
        max_nfev=65 if multi_frame else 25,
    )

    beta_new = np.clip(sol.x[pose_dim:], -3.0, 3.0)
    state.identity_coeffs = [float(v) for v in beta_new]
    apply_identity_coeffs(mesh, state.identity_coeffs, update_pins=True)

    # Apply solved poses back to every frame (keeping original currentTime at end)
    cur_mean_err = 0.0
    all_errs: List[float] = []
    try:
        for m, fd in enumerate(frame_data):
            f_num = fd["frame"]
            if f_num != state.current_frame():
                cmds.currentTime(f_num, edit=True)
            rv = sol.x[m * 6: m * 6 + 3]
            tv = sol.x[m * 6 + 3: m * 6 + 6].reshape(3, 1)
            R_m, _ = cv2.Rodrigues(rv.reshape(3, 1))
            animated_node = camera_utils.apply_cv_pose(
                mesh, cam, R_m, tv, track_mode=state.track_mode
            )
            if keyframe or state.auto_keyframe:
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

            # Compute per-pin pixel reprojection error on this frame
            P_f = np.array([p.local_pos for p in fd["active_pins"]], dtype=np.float64) * scale
            proj, _ = cv2.projectPoints(P_f, rv.reshape(3, 1), tv, fd["K"], dist_coeffs)
            errs = np.linalg.norm(proj.reshape(-1, 2) - fd["obs_uv"], axis=1)
            all_errs.extend(errs.tolist())
            if f_num == cur_f:
                for pin, err in zip(fd["active_pins"], errs):
                    pin.error_px = float(err)
                cur_mean_err = float(np.mean(errs)) if len(errs) else 0.0
    finally:
        if state.current_frame() != cur_f:
            cmds.currentTime(cur_f, edit=True)

    overall_err = float(np.mean(all_errs)) if all_errs else cur_mean_err
    state.last_mean_error = cur_mean_err if cur_mean_err > 0.0 else overall_err
    beta_norm = float(np.linalg.norm(beta_new))
    msg = (
        f"Reshaped '{mesh}' across {n_frames} frame(s) ({total_obs} pins) | "
        f"Err: {overall_err:.2f} px | Shape ||b||={beta_norm:.2f}"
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
