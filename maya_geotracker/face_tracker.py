"""Deformable BlendShape Face Tracker (FACS-style expression solver) for Maya GeoTracker."""

import json
import os
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

import maya.cmds as cmds
import maya.api.OpenMaya as om2
import maya.api.OpenMayaUI as omui2

import maya_geotracker.state as state_mod
from maya_geotracker import camera_utils, mesh_presets, tracker


def find_blendshape_nodes(mesh_transform: str) -> List[str]:
    """Return all Maya `blendShape` deformer nodes driving `mesh_transform`."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return []
    hist = cmds.listHistory(mesh_transform, pruneDagObjects=True) or []
    return [n for n in hist if cmds.nodeType(n) == "blendShape"]


def get_blendshape_targets(bs_node: str) -> List[str]:
    """Return ordered list of weight alias names on `bs_node`."""
    if not bs_node or not cmds.objExists(bs_node) or cmds.nodeType(bs_node) != "blendShape":
        return []
    names = cmds.listAttr(f"{bs_node}.w", multi=True) or []
    return [str(n) for n in names if n]


def _gaussian_mask(pts: np.ndarray, center: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Compute smooth 3D anisotropic Gaussian falloff in [0, 1] for each vertex."""
    diff = (pts - center.reshape(1, 3)) / np.maximum(radii.reshape(1, 3), 1e-4)
    d2 = np.sum(diff * diff, axis=1)
    return np.exp(-0.5 * np.minimum(d2, 20.0))


def _try_load_ict_facs_specs(
    mesh_transform: str, num_verts: int
) -> Optional[List[Tuple[str, np.ndarray]]]:
    """Load real Light-Stage FACS deltas from `ict_vfx_head_facs.npz` when mesh matches ICT topology."""
    npz_path = mesh_presets.ICT_FACS_NPZ
    if not os.path.isfile(npz_path):
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            t_names = [str(n) for n in data["target_names"].tolist()]
            deltas = np.asarray(data["deltas"], dtype=np.float64)
    except Exception:
        return None

    if deltas.ndim != 3:
        return None

    if cmds.attributeQuery(mesh_presets.SOURCE_VERT_MAP_ATTR, node=mesh_transform, exists=True):
        try:
            raw_map = cmds.getAttr(f"{mesh_transform}.{mesh_presets.SOURCE_VERT_MAP_ATTR}") or ""
            vert_map = json.loads(raw_map)
            if (
                isinstance(vert_map, list)
                and len(vert_map) == num_verts
                and max(vert_map) < deltas.shape[1]
            ):
                sliced = deltas[:, vert_map, :]
                return [(t_names[k], sliced[k]) for k in range(len(t_names))]
        except Exception:
            return None

    preset_id = ""
    if cmds.attributeQuery(mesh_presets.PRESET_ID_ATTR, node=mesh_transform, exists=True):
        preset_id = str(cmds.getAttr(f"{mesh_transform}.{mesh_presets.PRESET_ID_ATTR}") or "")
    if (preset_id == "ict_vfx_head" or num_verts == deltas.shape[1]) and num_verts == deltas.shape[1]:
        return [(t_names[k], deltas[k]) for k in range(len(t_names))]

    return None


def create_auto_face_blendshapes(mesh_transform: str) -> Tuple[bool, str, List[str]]:
    """Attach real ICT Light-Stage FACS BlendShapes (or procedural fallback) to Target Mesh."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False, "Select a valid Target Mesh (Head / Face Mask) first.", []

    existing = find_blendshape_nodes(mesh_transform)
    if existing:
        targets = get_blendshape_targets(existing[0])
        state = state_mod.GeoTrackerState.instance()
        state.blendshape_node = existing[0]
        state.blendshape_targets = list(targets)
        state.save_to_scene()
        state.notify()
        return True, f"Using existing blendShape '{existing[0]}' ({len(targets)} targets).", targets

    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)
    pts_raw = fn_mesh.getPoints(om2.MSpace.kObject)
    if len(pts_raw) < 20:
        return False, f"Mesh '{mesh_transform}' has too few vertices for facial blendshapes.", []

    V0 = np.asarray(pts_raw, dtype=np.float64)[:, :3]
    ict_specs = _try_load_ict_facs_specs(mesh_transform, len(V0))
    if ict_specs is not None:
        specs = ict_specs
        source_label = "ICT Light-Stage FACS"
    else:
        source_label = "procedural facial"
        bmin = V0.min(axis=0)
        bmax = V0.max(axis=0)
        ext = np.maximum(bmax - bmin, 1e-3)
        x_mid = 0.5 * (bmin[0] + bmax[0])

        # Detect nose tip automatically in the central facial strip
        central = (
            (np.abs(V0[:, 0] - x_mid) < 0.14 * ext[0])
            & (V0[:, 1] > bmin[1] + 0.25 * ext[1])
            & (V0[:, 1] < bmax[1] - 0.20 * ext[1])
        )
        if np.any(central):
            c_pts = V0[central]
            nose = c_pts[int(np.argmax(c_pts[:, 2]))]
        else:
            nose = np.array([x_mid, bmin[1] + 0.52 * ext[1], bmax[2]], dtype=np.float64)

        front_mask = V0[:, 2] > (nose[2] - 0.45 * ext[2])
        front_pts = V0[front_mask] if np.any(front_mask) else V0
        fmin = front_pts.min(axis=0)
        fmax = front_pts.max(axis=0)

        # Canonical scale S = nose-tip to top of forehead/crown (invariant to neck length!)
        nx, ny, nz = float(nose[0]), float(nose[1]), float(nose[2])
        S = max(float(bmax[1] - ny), 0.35 * float(ext[1]), 1.0)
        fw = max(float(fmax[0] - fmin[0]), 0.8 * S)

        # Anatomical landmarks relative to nose tip
        y_mouth = ny - 0.30 * S
        y_eye = ny + 0.26 * S
        y_brow = ny + 0.43 * S
        z_front = nz - 0.22 * S
        rz = 0.45 * S

        specs = []

        # 1. jawOpen: positive +X rotation moves +Z chin/lower-lip DOWNWARD (-Y) & slightly backward
        hinge = np.array([nx, ny + 0.05 * S, nz - 0.75 * S], dtype=np.float64)
        lip_split = y_mouth + 0.02 * S
        jaw_w = 1.0 / (1.0 + np.exp((V0[:, 1] - lip_split) / max(0.05 * S, 1e-3)))
        jaw_x = np.exp(-0.5 * ((V0[:, 0] - nx) / (0.45 * fw)) ** 2)
        jaw_y_cut = 1.0 / (1.0 + np.exp(((ny - 0.90 * S) - V0[:, 1]) / max(0.12 * S, 1e-3)))
        jaw_z = 1.0 / (1.0 + np.exp(((nz - 0.65 * S) - V0[:, 2]) / max(0.12 * S, 1e-3)))
        jw = (jaw_w * jaw_x * jaw_y_cut * jaw_z)[:, None]
        theta = 0.20  # +X rotation lowers +Z jaw downward
        rel = V0 - hinge.reshape(1, 3)
        ct, st = np.cos(theta), np.sin(theta)
        rot_y = rel[:, 1] * ct - rel[:, 2] * st
        rot_z = rel[:, 1] * st + rel[:, 2] * ct
        jaw_disp = np.zeros_like(V0)
        jaw_disp[:, 1] = (rot_y - rel[:, 1]) - 0.07 * S
        jaw_disp[:, 2] = rot_z - rel[:, 2]
        specs.append(("jawOpen", jaw_disp * jw))

        # 2 & 3. mouthSmile_L / mouthSmile_R
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            c = np.array([nx + sgn * 0.22 * fw, y_mouth, z_front], dtype=np.float64)
            r = np.array([0.16 * fw, 0.14 * S, rz], dtype=np.float64)
            w = _gaussian_mask(V0, c, r)[:, None]
            disp = np.array([sgn * 0.09 * fw, 0.10 * S, -0.05 * S], dtype=np.float64)
            specs.append((f"mouthSmile_{side}", w * disp))

        # 4 & 5. mouthFrown_L / mouthFrown_R
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            c = np.array([nx + sgn * 0.20 * fw, y_mouth - 0.02 * S, z_front], dtype=np.float64)
            r = np.array([0.15 * fw, 0.14 * S, rz], dtype=np.float64)
            w = _gaussian_mask(V0, c, r)[:, None]
            disp = np.array([-sgn * 0.02 * fw, -0.10 * S, -0.02 * S], dtype=np.float64)
            specs.append((f"mouthFrown_{side}", w * disp))

        # 6. mouthPucker
        c_puck = np.array([nx, y_mouth, z_front + 0.05 * S], dtype=np.float64)
        r_puck = np.array([0.22 * fw, 0.13 * S, rz], dtype=np.float64)
        w_puck = _gaussian_mask(V0, c_puck, r_puck)[:, None]
        puck_disp = np.zeros_like(V0)
        puck_disp[:, 0] = -(V0[:, 0] - nx) * 0.35
        puck_disp[:, 1] = -(V0[:, 1] - y_mouth) * 0.15
        puck_disp[:, 2] = 0.11 * S
        specs.append(("mouthPucker", w_puck * puck_disp))

        # 7. browInnerUp
        c_bi = np.array([nx, y_brow + 0.02 * S, z_front], dtype=np.float64)
        r_bi = np.array([0.20 * fw, 0.12 * S, rz], dtype=np.float64)
        w_bi = _gaussian_mask(V0, c_bi, r_bi)[:, None]
        specs.append(("browInnerUp", w_bi * np.array([0.0, 0.10 * S, 0.02 * S], dtype=np.float64)))

        # 8 & 9. browDown_L / browDown_R
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            c = np.array([nx + sgn * 0.25 * fw, y_brow, z_front], dtype=np.float64)
            r = np.array([0.19 * fw, 0.11 * S, rz], dtype=np.float64)
            w = _gaussian_mask(V0, c, r)[:, None]
            disp = np.array([-sgn * 0.04 * fw, -0.09 * S, 0.015 * S], dtype=np.float64)
            specs.append((f"browDown_{side}", w * disp))

        # 10 & 11. eyeBlink_L / eyeBlink_R (pulls upper eyelid downward onto lower lid)
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            c = np.array([nx + sgn * 0.26 * fw, y_eye + 0.04 * S, z_front], dtype=np.float64)
            r = np.array([0.15 * fw, 0.08 * S, rz], dtype=np.float64)
            w = _gaussian_mask(V0, c, r)[:, None]
            disp = np.array([0.0, -0.09 * S, 0.025 * S], dtype=np.float64)
            specs.append((f"eyeBlink_{side}", w * disp))

        # 12 & 13. cheekSquint_L / cheekSquint_R
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            c = np.array([nx + sgn * 0.30 * fw, ny - 0.04 * S, z_front], dtype=np.float64)
            r = np.array([0.19 * fw, 0.15 * S, rz], dtype=np.float64)
            w = _gaussian_mask(V0, c, r)[:, None]
            disp = np.array([-sgn * 0.03 * fw, 0.08 * S, 0.035 * S], dtype=np.float64)
            specs.append((f"cheekSquint_{side}", w * disp))

    tmp_meshes: List[str] = []
    target_names: List[str] = []
    try:
        for t_name, delta in specs:
            dup = cmds.duplicate(mesh_transform, name=f"__gt_bs_{t_name}")[0]
            # Remove any children/history on temporary target duplicate
            dup_dag = camera_utils.get_mesh_shape_dag(dup)
            fn_dup = om2.MFnMesh(dup_dag)
            new_pts = V0 + delta
            mp_arr = om2.MPointArray([om2.MPoint(float(p[0]), float(p[1]), float(p[2])) for p in new_pts])
            fn_dup.setPoints(mp_arr, om2.MSpace.kObject)
            tmp_meshes.append(dup)
            target_names.append(t_name)

        bs_node = cmds.blendShape(*tmp_meshes, mesh_transform, name="geoTrack_faceBS", frontOfChain=True)[0]
        # Rename aliases cleanly to exact FACS names without __gt_bs_ prefix
        for idx, t_name in enumerate(target_names):
            try:
                cmds.aliasAttr(t_name, f"{bs_node}.w[{idx}]")
            except Exception:
                pass
    finally:
        for tm in tmp_meshes:
            if cmds.objExists(tm):
                try:
                    cmds.delete(tm)
                except Exception:
                    pass

    actual_targets = get_blendshape_targets(bs_node)
    state = state_mod.GeoTrackerState.instance()
    state.blendshape_node = bs_node
    state.blendshape_targets = list(actual_targets)
    state.save_to_scene()
    state.notify()
    return True, f"Created '{bs_node}' with {len(actual_targets)} {source_label} BlendShape targets.", actual_targets


def extract_blendshape_deltas(
    mesh_transform: str,
    bs_node: str,
    target_names: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract base local vertices V0 (N, 3) and per-target vertex deltas (K, N, 3) from `bs_node`."""
    all_targets = get_blendshape_targets(bs_node)
    if not all_targets:
        raise RuntimeError(f"BlendShape '{bs_node}' has no targets.")

    # Save current weight values & temporarily silence unconnected targets
    saved_vals: Dict[str, float] = {}
    locked_or_conn: Dict[str, bool] = {}
    for t in all_targets:
        plug = f"{bs_node}.{t}"
        saved_vals[t] = float(cmds.getAttr(plug))
        is_conn = bool(cmds.listConnections(plug, source=True, destination=False))
        is_lock = bool(cmds.getAttr(plug, lock=True))
        locked_or_conn[t] = is_conn or is_lock

    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)

    # Temporarily disconnect any keyframe animCurves during delta probe, restore in finally
    broken_conns: List[Tuple[str, str]] = []
    try:
        for t in all_targets:
            plug = f"{bs_node}.{t}"
            src = cmds.listConnections(plug, source=True, destination=False, plugs=True) or []
            if src:
                cmds.disconnectAttr(src[0], plug)
                broken_conns.append((src[0], plug))
            if not cmds.getAttr(plug, lock=True):
                cmds.setAttr(plug, 0.0)

        V0 = np.asarray(fn_mesh.getPoints(om2.MSpace.kObject), dtype=np.float64)[:, :3].copy()
        num_v = len(V0)
        deltas = np.zeros((len(target_names), num_v, 3), dtype=np.float64)

        for k, t in enumerate(target_names):
            plug = f"{bs_node}.{t}"
            if cmds.objExists(plug) and not cmds.getAttr(plug, lock=True):
                cmds.setAttr(plug, 1.0)
                Vk = np.asarray(fn_mesh.getPoints(om2.MSpace.kObject), dtype=np.float64)[:, :3]
                deltas[k] = Vk - V0
                cmds.setAttr(plug, 0.0)
    finally:
        for t, val in saved_vals.items():
            plug = f"{bs_node}.{t}"
            try:
                if not cmds.getAttr(plug, lock=True):
                    cmds.setAttr(plug, val)
            except Exception:
                pass
        for src_p, dst_p in broken_conns:
            try:
                cmds.connectAttr(src_p, dst_p, force=True)
            except Exception:
                pass

    max_disp = np.max(np.linalg.norm(deltas, axis=2), axis=0)
    active_vert_mask = max_disp > 1e-4
    return V0, deltas, active_vert_mask


def _build_deforming_region_mask(
    mesh_transform: str,
    camera_transform: str,
    K_img: np.ndarray,
    img_w: int,
    img_h: int,
    active_vert_mask: np.ndarray,
    excluded_faces: Optional[List[int]] = None,
) -> np.ndarray:
    """Rasterize only triangles touching deforming blendshape vertices into a uint8 mask."""
    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)
    pts = fn_mesh.getPoints(om2.MSpace.kObject)
    if len(pts) == 0:
        return np.zeros((img_h, img_w), dtype=np.uint8)

    scale = camera_utils.get_mesh_scale(mesh_transform)
    R_cv, t_cv = camera_utils.get_object_to_cv_cam(mesh_transform, camera_transform)
    pts_np = np.asarray(pts, dtype=np.float64)[:, :3] * scale
    pts_cv = (R_cv @ pts_np.T) + t_cv

    tri_idx, tri_face_ids = tracker._get_cached_mesh_topology(fn_mesh, mesh_dag)
    if len(tri_idx) == 0:
        return np.zeros((img_h, img_w), dtype=np.uint8)

    z = pts_cv[2, :]
    valid = z > 1e-4
    tri_active = (
        active_vert_mask[tri_idx[:, 0]]
        | active_vert_mask[tri_idx[:, 1]]
        | active_vert_mask[tri_idx[:, 2]]
    )
    tri_valid = valid[tri_idx[:, 0]] & valid[tri_idx[:, 1]] & valid[tri_idx[:, 2]] & tri_active
    if excluded_faces:
        tri_valid = tri_valid & (~np.isin(tri_face_ids, np.asarray(excluded_faces, dtype=np.int32)))

    tri_idx = tri_idx[tri_valid]
    if len(tri_idx) == 0:
        return np.zeros((img_h, img_w), dtype=np.uint8)

    p0_cv = pts_cv[:, tri_idx[:, 0]].T
    p1_cv = pts_cv[:, tri_idx[:, 1]].T
    p2_cv = pts_cv[:, tri_idx[:, 2]].T
    front = np.sum(np.cross(p1_cv - p0_cv, p2_cv - p0_cv) * (-p0_cv), axis=1) > 0.0
    if int(np.sum(front)) >= max(1, int(0.15 * len(tri_idx))):
        tri_idx = tri_idx[front]

    z_safe = np.where(valid, z, 1.0)
    u = np.where(valid, K_img[0, 0] * (pts_cv[0, :] / z_safe) + K_img[0, 2], -1000.0)
    v = np.where(valid, K_img[1, 1] * (pts_cv[1, :] / z_safe) + K_img[1, 2], -1000.0)

    ux = u[tri_idx]
    vy = v[tri_idx]
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    span = np.maximum(ux.max(axis=1) - ux.min(axis=1), vy.max(axis=1) - vy.min(axis=1))
    tiny = span <= 3.0
    if np.any(tiny):
        tx_t = ux[tiny]
        ty_t = vy[tiny]
        all_x = np.clip(np.round(np.hstack([tx_t, tx_t.mean(axis=1, keepdims=True)])).astype(np.int32).ravel(), 0, img_w - 1)
        all_y = np.clip(np.round(np.hstack([ty_t, ty_t.mean(axis=1, keepdims=True)])).astype(np.int32).ravel(), 0, img_h - 1)
        mask[all_y, all_x] = 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))

    large = ~tiny
    if np.any(large):
        polys = np.round(np.stack([ux[large], vy[large]], axis=-1)).astype(np.int32)
        for tri in polys:
            cv2.fillConvexPoly(mask, tri, 255)

    eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return eroded if cv2.countNonZero(eroded) > 120 else mask


def _sample_deforming_features(
    mesh_transform: str,
    camera_transform: str,
    gray_img: np.ndarray,
    K_img: np.ndarray,
    V0: np.ndarray,
    deltas: np.ndarray,
    active_vert_mask: np.ndarray,
    excluded_faces: Optional[List[int]],
    occ_mask_2d: Optional[np.ndarray],
    occlusion_meshes: Optional[List[str]],
    dist_coeffs: Optional[np.ndarray],
    max_features: int = 240,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample image corners & grid points on deforming surface, returning (p0_local, d_local, img_pts)."""
    img_h, img_w = gray_img.shape[:2]
    mask = _build_deforming_region_mask(
        mesh_transform, camera_transform, K_img, img_w, img_h, active_vert_mask, excluded_faces=excluded_faces
    )
    if occ_mask_2d is not None:
        mask[occ_mask_2d > 0] = 0

    corners = cv2.goodFeaturesToTrack(
        gray_img, maxCorners=max_features, qualityLevel=0.008, minDistance=5, mask=mask, blockSize=7
    )
    pts_list: List[np.ndarray] = []
    if corners is not None and len(corners) > 0:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 25, 0.01)
        corners = cv2.cornerSubPix(gray_img, corners, (5, 5), (-1, -1), crit)
        pts_list.append(corners.reshape(-1, 2).astype(np.float64))

    # Supplement with sparse uniform grid inside active mask so smooth skin/eyelids stay constrained
    ys, xs = np.where(mask > 0)
    if len(xs) > 0:
        stride = max(1, len(xs) // 90)
        grid_pts = np.column_stack([xs[::stride], ys[::stride]]).astype(np.float64)
        pts_list.append(grid_pts)

    if not pts_list:
        k_cnt = deltas.shape[0]
        return np.empty((0, 3)), np.empty((0, k_cnt, 3)), np.empty((0, 2))

    pts_2d = np.vstack(pts_list)

    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)
    mesh_accel = fn_mesh.autoUniformGridParams()
    scale = camera_utils.get_mesh_scale(mesh_transform)

    M_cam_world = camera_utils.get_world_matrix_col(camera_transform)
    M_mesh_world = camera_utils.mmatrix_to_col_np(mesh_dag.inclusiveMatrix())
    M_mesh_inv = camera_utils.mmatrix_to_col_np(mesh_dag.inclusiveMatrixInverse())
    M_cam_to_local = M_mesh_inv @ M_cam_world

    cam_origin_world = M_cam_world[:3, 3]
    cam_origin_local = M_cam_to_local[:3, 3]
    local_origin_fp = om2.MFloatPoint(
        float(cam_origin_local[0]), float(cam_origin_local[1]), float(cam_origin_local[2])
    )
    blockers = tracker._prepare_3d_blockers(occlusion_meshes or [], mesh_transform, M_cam_world)

    rays_xy = camera_utils.undistort_pixels_to_rays(pts_2d, K_img, dist_coeffs)
    rays_maya_cam = np.column_stack([rays_xy[:, 0], -rays_xy[:, 1], np.full(len(rays_xy), -1.0)])
    rays_local = (M_cam_to_local[:3, :3] @ rays_maya_cam.T).T
    norms = np.linalg.norm(rays_local, axis=1, keepdims=True)
    valid_ray = norms[:, 0] > 1e-8
    rays_local = np.divide(rays_local, np.where(norms > 1e-8, norms, 1.0))

    excluded_set = set(excluded_faces) if excluded_faces else set()
    p0_out: List[np.ndarray] = []
    d_out: List[np.ndarray] = []
    img_out: List[List[float]] = []

    for i in range(len(pts_2d)):
        if not valid_ray[i]:
            continue
        rl = rays_local[i]
        local_dir_fv = om2.MFloatVector(float(rl[0]), float(rl[1]), float(rl[2]))
        hit = fn_mesh.closestIntersection(
            local_origin_fp, local_dir_fv, om2.MSpace.kObject, 1e6, False, accelParams=mesh_accel
        )
        if hit is None:
            continue
        hit_pt, hit_param, hit_face, hit_tri, bary1, bary2 = hit
        if hit_face < 0 or hit_param <= 0.0:
            continue
        if excluded_set and hit_face in excluded_set:
            continue

        if blockers:
            hit_world = (M_mesh_world @ np.array([hit_pt.x, hit_pt.y, hit_pt.z, 1.0]))[:3]
            target_world_dist = float(np.linalg.norm(hit_world - cam_origin_world))
            occluded_3d = False
            ray_mc = rays_maya_cam[i]
            for fn_b, b_accel, M_cam_to_b, M_b_world, b_orig_fp in blockers:
                b_dir = M_cam_to_b[:3, :3] @ ray_mc
                b_norm = float(np.linalg.norm(b_dir))
                if b_norm < 1e-8:
                    continue
                b_dir /= b_norm
                b_hit = fn_b.closestIntersection(
                    b_orig_fp,
                    om2.MFloatVector(float(b_dir[0]), float(b_dir[1]), float(b_dir[2])),
                    om2.MSpace.kObject, 1e6, False, accelParams=b_accel,
                )
                if b_hit is not None:
                    bh_pt, bh_param, bh_face, *_ = b_hit
                    if bh_face >= 0 and bh_param > 0.0:
                        bh_world = (M_b_world @ np.array([bh_pt.x, bh_pt.y, bh_pt.z, 1.0]))[:3]
                        if float(np.linalg.norm(bh_world - cam_origin_world)) < target_world_dist - 1e-3:
                            occluded_3d = True
                            break
            if occluded_3d:
                continue

        v0, v1, v2 = fn_mesh.getPolygonTriangleVertices(hit_face, hit_tri)
        b0 = float(bary1)
        b1 = float(bary2)
        b2 = 1.0 - b0 - b1

        p0_loc = (b0 * V0[v0] + b1 * V0[v1] + b2 * V0[v2]) * scale
        d_loc = (b0 * deltas[:, v0] + b1 * deltas[:, v1] + b2 * deltas[:, v2]) * scale
        if float(np.max(np.linalg.norm(d_loc, axis=1))) < 1e-4:
            continue

        p0_out.append(p0_loc)
        d_out.append(d_loc)
        img_out.append([float(pts_2d[i, 0]), float(pts_2d[i, 1])])

    if not p0_out:
        k_cnt = deltas.shape[0]
        return np.empty((0, 3)), np.empty((0, k_cnt, 3)), np.empty((0, 2))
    return (
        np.array(p0_out, dtype=np.float64),
        np.array(d_out, dtype=np.float64),
        np.array(img_out, dtype=np.float64),
    )


def _solve_blendshape_weights_step(
    p0_local: np.ndarray,
    d_local: np.ndarray,
    img_obs: np.ndarray,
    R_next: np.ndarray,
    t_next: np.ndarray,
    K_next: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
    w_prev: np.ndarray,
    w_neutral: np.ndarray,
    smooth_reg: float,
    neutral_reg: float,
) -> np.ndarray:
    """Solve bounded [0..1] blendshape weights for a single frame via Soft-L1 TRF."""
    m_pts, k_cnt, _ = d_local.shape
    P0_cv = (p0_local @ R_next.T) + t_next.reshape(1, 3)  # (M, 3)
    D_cv = np.einsum("mka,ba->mkb", d_local, R_next)     # (M, K, 3)

    fx, fy = float(K_next[0, 0]), float(K_next[1, 1])
    cx, cy = float(K_next[0, 2]), float(K_next[1, 2])
    has_dist = dist_coeffs is not None
    k1 = float(dist_coeffs[0]) if has_dist else 0.0
    k2 = float(dist_coeffs[1]) if has_dist else 0.0

    scale_reg = float(np.sqrt(max(1, m_pts)))
    sm_w = scale_reg * float(smooth_reg)
    nu_w = scale_reg * float(neutral_reg)
    x0 = np.clip(w_prev, 0.0, 1.0).astype(np.float64)

    def residuals(w: np.ndarray) -> np.ndarray:
        P = P0_cv + np.einsum("k,mkc->mc", w, D_cv)
        z = np.maximum(P[:, 2], 1e-4)
        xn = P[:, 0] / z
        yn = P[:, 1] / z
        if has_dist:
            r2 = xn * xn + yn * yn
            rad = 1.0 + k1 * r2 + k2 * r2 * r2
            xn = xn * rad
            yn = yn * rad
        u_hat = fx * xn + cx
        v_hat = fy * yn + cy
        reproj = np.empty(m_pts * 2, dtype=np.float64)
        reproj[0::2] = u_hat - img_obs[:, 0]
        reproj[1::2] = v_hat - img_obs[:, 1]
        reg_sm = (w - w_prev) * sm_w
        reg_nu = (w - w_neutral) * nu_w
        return np.concatenate([reproj, reg_sm, reg_nu])

    res = least_squares(
        residuals,
        x0,
        bounds=(0.0, 1.0),
        method="trf",
        loss="soft_l1",
        f_scale=1.5,
        max_nfev=45,
    )
    return np.clip(res.x, 0.0, 1.0)


def track_blendshapes_range(
    start_frame: int,
    end_frame: int,
    target_names: Optional[List[str]] = None,
    smoothness: float = 0.5,
    neutral_reg: float = 0.15,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[bool, str]:
    """Track facial BlendShape weights from `start_frame` to `end_frame` over existing rigid pose."""
    state = state_mod.GeoTrackerState.instance()
    mesh = state.mesh_transform
    cam = state.camera_transform
    bs_node = state.blendshape_node

    if not mesh or not cmds.objExists(mesh) or not cam or not cmds.objExists(cam):
        return False, "Select a valid Target Mesh and Camera first."
    if not bs_node or not cmds.objExists(bs_node):
        found = find_blendshape_nodes(mesh)
        if not found:
            return False, "No BlendShape deformer found on Target Mesh. Create or attach one first."
        bs_node = found[0]
        state.blendshape_node = bs_node

    all_targets = get_blendshape_targets(bs_node)
    if target_names:
        active_targets = [t for t in target_names if t in all_targets]
    elif state.blendshape_targets:
        active_targets = [t for t in state.blendshape_targets if t in all_targets]
    else:
        active_targets = list(all_targets)

    if not active_targets:
        return False, "Select at least 1 BlendShape target to track."

    img_plane = tracker.get_camera_image_plane(cam)
    if not img_plane:
        return False, f"No Image Plane found on camera '{cam}'."

    step = 1 if end_frame >= start_frame else -1
    frames = list(range(start_frame, end_frame + step, step))
    if len(frames) < 2:
        return False, "Need at least 2 frames to track expressions."

    try:
        V0, deltas, active_vert_mask = extract_blendshape_deltas(mesh, bs_node, active_targets)
    except Exception as exc:
        return False, f"Failed to inspect BlendShape deltas: {exc}"

    if not np.any(active_vert_mask):
        return False, "Selected BlendShape targets produce zero vertex deformation."

    # Read neutral reference weights at state.face_neutral_frame (or zero if outside/unkeyed)
    neutral_f = int(state.face_neutral_frame)
    w_neutral = np.array(
        [float(cmds.getAttr(f"{bs_node}.{t}", time=neutral_f)) for t in active_targets],
        dtype=np.float64,
    )

    cmds.currentTime(start_frame, edit=True)
    w_prev = np.array(
        [float(cmds.getAttr(f"{bs_node}.{t}")) for t in active_targets],
        dtype=np.float64,
    )
    for t in active_targets:
        cmds.setKeyframe(bs_node, attribute=t, time=start_frame)

    gray_prev, _pyr, err_msg = tracker._get_frame_gray_and_pyramid(img_plane, frames[0])
    if gray_prev is None:
        return False, err_msg or f"Cannot read frame {frames[0]}."

    dist_coeffs = camera_utils.get_dist_coeffs(state.lens_k1, state.lens_k2)

    state.tracking_active = True
    state.cancel_tracking = False
    state.notify()

    tracked = 0
    total_steps = len(frames) - 1
    try:
        for i in range(total_steps):
            if state.cancel_tracking:
                return True, f"FaceTrack stopped at frame {frames[i]} ({tracked} frames tracked)."

            f_prev = frames[i]
            f_next = frames[i + 1]
            gray_next, _p2, err_msg = tracker._get_frame_gray_and_pyramid(img_plane, f_next)
            if gray_next is None:
                return False, f"Stopped: {err_msg}"

            img_h, img_w = gray_prev.shape[:2]
            cmds.currentTime(f_prev, edit=True)
            K_prev = tracker.get_image_plate_intrinsics(cam, img_w, img_h)
            occ_prev = (
                tracker.load_2d_occlusion_mask(
                    state.mask_2d_path,
                    f_prev,
                    img_w,
                    img_h,
                    invert=state.mask_2d_invert,
                    strict_sequence=state.mask_2d_sequence_mode,
                )
                if state.mask_2d_path else None
            )

            p0_loc, d_loc, img_pts_prev = _sample_deforming_features(
                mesh, cam, gray_prev, K_prev, V0, deltas, active_vert_mask,
                excluded_faces=state.excluded_faces,
                occ_mask_2d=occ_prev,
                occlusion_meshes=state.occlusion_meshes,
                dist_coeffs=dist_coeffs,
            )

            if len(p0_loc) >= 6:
                p0_cv = img_pts_prev.reshape(-1, 1, 2).astype(np.float32)
                win_sz = (21, 21) if img_w >= 1200 else (17, 17)
                lk_params = dict(
                    winSize=win_sz,
                    maxLevel=4,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, 0.005),
                )
                p1, st_f, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray_next, p0_cv, None, **lk_params)
                p0_b, st_b, _ = (
                    cv2.calcOpticalFlowPyrLK(gray_next, gray_prev, p1, None, **lk_params)
                    if p1 is not None else (None, None, None)
                )

                if p1 is not None and p0_b is not None and st_f is not None and st_b is not None:
                    fb_err = np.linalg.norm((p0_cv - p0_b).reshape(-1, 2), axis=1)
                    good = (st_f.flatten() == 1) & (st_b.flatten() == 1) & (fb_err < 1.35)
                    if int(np.sum(good)) < 8:
                        good = (st_f.flatten() == 1) & (st_b.flatten() == 1) & (fb_err < 2.2)

                    if state.mask_2d_path:
                        occ_next = tracker.load_2d_occlusion_mask(
                            state.mask_2d_path,
                            f_next,
                            img_w,
                            img_h,
                            invert=state.mask_2d_invert,
                            strict_sequence=state.mask_2d_sequence_mode,
                        )
                        if occ_next is not None:
                            pts_n = p1.reshape(-1, 2)
                            for idx_p in range(len(good)):
                                if not good[idx_p]:
                                    continue
                                ux = int(round(pts_n[idx_p, 0]))
                                vy = int(round(pts_n[idx_p, 1]))
                                if 0 <= ux < img_w and 0 <= vy < img_h and occ_next[vy, ux] > 0:
                                    good[idx_p] = False

                    cmds.currentTime(f_next, edit=True)
                    if int(np.sum(good)) >= 6:
                        K_next = tracker.get_image_plate_intrinsics(cam, img_w, img_h)
                        R_next, t_next = camera_utils.get_object_to_cv_cam(mesh, cam)
                        w_new = _solve_blendshape_weights_step(
                            p0_loc[good],
                            d_loc[good],
                            p1.reshape(-1, 2)[good].astype(np.float64),
                            R_next,
                            t_next,
                            K_next,
                            dist_coeffs,
                            w_prev,
                            w_neutral,
                            smooth_reg=smoothness,
                            neutral_reg=neutral_reg,
                        )
                    else:
                        w_new = w_prev.copy()
                else:
                    cmds.currentTime(f_next, edit=True)
                    w_new = w_prev.copy()
            else:
                cmds.currentTime(f_next, edit=True)
                w_new = w_prev.copy()

            for idx_t, t_name in enumerate(active_targets):
                plug = f"{bs_node}.{t_name}"
                val = float(w_new[idx_t])
                if not cmds.getAttr(plug, lock=True):
                    cmds.setAttr(plug, val)
                    cmds.setKeyframe(bs_node, attribute=t_name, time=f_next, value=val)

            w_prev = w_new
            tracked += 1
            gray_prev = gray_next
            msg = f"FaceTrack F{f_prev}->{f_next} ({len(p0_loc)} pts, {len(active_targets)} shapes)"
            state.last_status = msg
            if progress_cb:
                progress_cb(i + 1, total_steps, msg)
            try:
                omui2.M3dView.active3dView().refresh(False, True)
            except Exception:
                pass
    finally:
        state.tracking_active = False
        state.cancel_tracking = False
        state.notify()

    return True, f"Tracked facial expressions across {tracked} frame(s) ({start_frame} -> {end_frame})."


def smooth_blendshapes(
    bs_node: str,
    target_names: List[str],
    start_frame: int,
    end_frame: int,
    window: int = 5,
) -> Tuple[bool, str]:
    """Apply Savitzky-Golay temporal smoothing to BlendShape animation curves (clamped [0, 1])."""
    if not bs_node or not cmds.objExists(bs_node):
        return False, "No valid BlendShape node."
    if not target_names:
        return False, "No BlendShape targets selected."

    f0, f1 = min(int(start_frame), int(end_frame)), max(int(start_frame), int(end_frame))
    frames = list(range(f0, f1 + 1))
    n = len(frames)
    if n < 5:
        return False, "Need at least 5 frames to smooth expressions."

    win = int(window)
    if win % 2 == 0:
        win += 1
    win = max(3, min(win, n if n % 2 == 1 else n - 1))
    poly = min(2, win - 1)

    for t in target_names:
        plug = f"{bs_node}.{t}"
        if not cmds.objExists(plug) or cmds.getAttr(plug, lock=True):
            continue
        vals = np.array([float(cmds.getAttr(plug, time=f)) for f in frames], dtype=np.float64)
        smoothed = np.clip(savgol_filter(vals, window_length=win, polyorder=poly), 0.0, 1.0)
        for idx, f in enumerate(frames):
            cmds.setKeyframe(bs_node, attribute=t, time=f, value=float(smoothed[idx]))

    return True, f"Smoothed {len(target_names)} BlendShape curve(s) across F{f0}..{f1} (window={win})."


def reset_blendshapes(
    bs_node: str,
    target_names: List[str],
    delete_keys: bool = True,
) -> Tuple[bool, str]:
    """Reset selected BlendShape targets back to 0.0 (optionally clearing keyframes)."""
    if not bs_node or not cmds.objExists(bs_node):
        return False, "No valid BlendShape node."
    if not target_names:
        return False, "No BlendShape targets selected."

    for t in target_names:
        plug = f"{bs_node}.{t}"
        if not cmds.objExists(plug):
            continue
        if delete_keys:
            try:
                cmds.cutKey(bs_node, attribute=t, clear=True)
            except Exception:
                pass
        if not cmds.getAttr(plug, lock=True):
            cmds.setAttr(plug, 0.0)

    return True, f"Reset {len(target_names)} BlendShape target(s) to 0.0."
