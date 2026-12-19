"""High-Accuracy Feature-Guided Optical Flow Auto-Tracker & Bidirectional Refiner for Maya GeoTracker.

Upgrades over basic vertex tracking:
1. Projects front-facing mesh triangles into a binary mask (eroded to avoid background silhouettes).
2. Detects crisp high-contrast image corners (Shi-Tomasi + sub-pixel refinement) inside the mesh mask
   on CLAHE-enhanced grayscale frames, then raycasts each 2D feature onto the exact 3D mesh surface.
3. Tracks features with 4-level Bidirectional Pyramidal Lucas-Kanade Optical Flow (strict FB check).
4. Solves 6-DoF pose with RANSAC + Robust Soft-L1 Levenberg-Marquardt (rejects blinking/occlusions/glare).
5. Supports Bidirectional Refine between Pin Keyframes using Quaternion SLERP + smooth translation blend.
"""

import os
import re
from contextlib import contextmanager
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp

import maya.cmds as cmds
import maya.api.OpenMaya as om2
import maya.api.OpenMayaUI as omui2

import maya_geotracker.state as state_mod
from maya_geotracker import camera_utils


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_LK_WIN_SIZE = (25, 25)
_LK_MAX_LEVEL = 4

# Pre-analyzed CLAHE grayscale frame cache: (image_plane_base_path, frame, max_dim) -> gray (np.ndarray)
_ANALYSIS_CACHE: Dict[Tuple[str, int, int], np.ndarray] = {}

# Mesh triangle topology cache: dag_full_path -> (num_verts, num_polys, tri_idx, tri_face_ids)
_MESH_TOPO_CACHE: Dict[str, Tuple[int, int, np.ndarray, np.ndarray]] = {}


def clear_mesh_cache() -> None:
    """Clear cached mesh triangle topology arrays."""
    _MESH_TOPO_CACHE.clear()


@contextmanager
def _suspend_viewport_refresh():
    """Suspend intermediate Maya viewport redraws while stepping/solving frames."""
    suspended = False
    try:
        cmds.refresh(suspend=True)
        suspended = True
    except Exception:
        pass
    try:
        yield
    finally:
        if suspended:
            try:
                cmds.refresh(suspend=False)
            except Exception:
                pass


def _get_cached_mesh_topology(
    fn_mesh: om2.MFnMesh, dag_path: om2.MDagPath
) -> Tuple[np.ndarray, np.ndarray]:
    """Return cached (tri_idx (T, 3), tri_face_ids (T,)) for `fn_mesh`."""
    key = dag_path.fullPathName()
    n_verts = int(fn_mesh.numVertices)
    n_polys = int(fn_mesh.numPolygons)
    cached = _MESH_TOPO_CACHE.get(key)
    if cached is not None and cached[0] == n_verts and cached[1] == n_polys:
        return cached[2], cached[3]

    tri_counts, tri_verts = fn_mesh.getTriangles()
    tri_idx = np.asarray(tri_verts, dtype=np.int32).reshape(-1, 3)
    tri_face_ids = np.repeat(np.arange(len(tri_counts), dtype=np.int32), np.asarray(tri_counts, dtype=np.int32))
    _MESH_TOPO_CACHE[key] = (n_verts, n_polys, tri_idx, tri_face_ids)
    return tri_idx, tri_face_ids


def clear_analysis_cache() -> None:
    """Free all pre-analyzed CLAHE frames from memory."""
    _ANALYSIS_CACHE.clear()
    try:
        from maya_geotracker import rigid_tracker
        rigid_tracker.clear_rigid_caches()
    except Exception:
        pass


def get_analysis_cache_count() -> int:
    return len(_ANALYSIS_CACHE)


def _get_frame_gray_and_pyramid(
    image_plane: str, frame: int
) -> Tuple[Optional[np.ndarray], None, Optional[str]]:
    """Fetch CLAHE-enhanced grayscale frame from cache if analyzed, otherwise load on demand."""
    base_key = cmds.getAttr(f"{image_plane}.imageName") or image_plane
    st = state_mod.GeoTrackerState.instance()
    max_dim = int(st.track_proxy_max_dim)
    enh_mode = str(getattr(st, "track_plate_enhance", "standard") or "standard")
    cache_key = (base_key, int(frame), max_dim, enh_mode)
    cached = _ANALYSIS_CACHE.get(cache_key)
    if cached is not None:
        return cached, None, None

    path = resolve_image_path_for_frame(image_plane, frame)
    if not path:
        return None, None, f"Missing image file for frame {frame}."
    gray = _read_enhanced_gray(path, max_dim=max_dim, enhance_mode=enh_mode)
    if gray is None:
        return None, None, f"Failed to read image: {path}"
    return gray, None, None


def analyze_range(
    start_frame: int,
    end_frame: int,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[bool, str]:
    """Pre-read footage and apply CLAHE into RAM cache for rapid Track & Refine (zero disk I/O)."""
    state = state_mod.GeoTrackerState.instance()
    cam = state.camera_transform
    if not cam or not cmds.objExists(cam):
        return False, "Select a valid Camera first."
    img_plane = get_camera_image_plane(cam)
    if not img_plane:
        return False, f"No Image Plane found on camera '{cam}'."

    f0, f1 = min(int(start_frame), int(end_frame)), max(int(start_frame), int(end_frame))
    frames = list(range(f0, f1 + 1))
    base_key = cmds.getAttr(f"{img_plane}.imageName") or img_plane
    max_dim = int(state.track_proxy_max_dim)
    enh_mode = str(getattr(state, "track_plate_enhance", "standard") or "standard")

    state.tracking_active = True
    state.cancel_tracking = False
    state.notify()

    loaded = 0
    try:
        for idx, f in enumerate(frames):
            if state.cancel_tracking:
                return True, f"Analyze stopped ({loaded} frames cached)."
            cache_key = (base_key, f, max_dim, enh_mode)
            if cache_key not in _ANALYSIS_CACHE:
                path = resolve_image_path_for_frame(img_plane, f)
                if not path:
                    return False, f"Missing image file for frame {f}."
                gray = _read_enhanced_gray(path, max_dim=max_dim, enhance_mode=enh_mode)
                if gray is None:
                    return False, f"Failed to read image: {path}"
                _ANALYSIS_CACHE[cache_key] = gray
            loaded += 1
            if progress_cb:
                progress_cb(idx + 1, len(frames), f"Analyzing frame {f} ({idx + 1}/{len(frames)})...")
    finally:
        state.tracking_active = False
        state.cancel_tracking = False
        state.notify()

    return True, f"Analyzed & cached {loaded} frame(s) ({f0}..{f1}) — Track & Refine are now accelerated!"


# ---------------------------------------------------------------------------
# Image Sequence & Camera Plate Intrinsics
# ---------------------------------------------------------------------------

def get_camera_image_plane(camera_transform: str) -> Optional[str]:
    """Return the first active imagePlane shape with a non-empty imageName connected to `camera_transform`."""
    if not camera_transform or not cmds.objExists(camera_transform):
        return None
    cam_shapes = cmds.listRelatives(camera_transform, shapes=True, type="camera", fullPath=True) or []
    if not cam_shapes:
        return None
    cam_shape = cam_shapes[0]
    planes = cmds.listConnections(cam_shape, type="imagePlane") or []
    candidates = []
    for p in planes:
        if cmds.nodeType(p) == "imagePlane":
            candidates.append(p)
        else:
            shapes = cmds.listRelatives(p, shapes=True, type="imagePlane", fullPath=True) or []
            candidates.extend(shapes)

    for ip in candidates:
        img_name = cmds.getAttr(f"{ip}.imageName") or ""
        if img_name.strip():
            return ip
    return candidates[0] if candidates else None


def resolve_image_path_for_frame(image_plane: str, frame: int) -> Optional[str]:
    """Resolve the disk file path for `image_plane` at the given timeline `frame`."""
    if not image_plane or not cmds.objExists(image_plane):
        return None
    base_path = cmds.getAttr(f"{image_plane}.imageName") or ""
    if not base_path:
        return None

    use_seq = bool(cmds.getAttr(f"{image_plane}.useFrameExtension"))
    if not use_seq:
        return base_path if os.path.isfile(base_path) else None

    offset = int(round(cmds.getAttr(f"{image_plane}.frameOffset") or 0))
    target_num = int(frame) + offset

    directory, filename = os.path.split(base_path)
    stem, ext = os.path.splitext(filename)
    matches = list(re.finditer(r"(\d+)", stem))
    if not matches:
        return base_path if os.path.isfile(base_path) else None

    m = matches[-1]
    pad = len(m.group(1))
    num_str = f"{target_num:0{pad}d}" if target_num >= 0 else str(target_num)
    new_stem = stem[:m.start()] + num_str + stem[m.end():]
    candidate = os.path.join(directory, new_stem + ext)
    return candidate if os.path.isfile(candidate) else None


def _read_enhanced_gray(
    path: str, max_dim: int = 0, enhance_mode: str = "standard"
) -> Optional[np.ndarray]:
    if enhance_mode == "skin_detail":
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        if max_dim and max_dim > 0:
            h, w = bgr.shape[:2]
            cur_max = max(h, w)
            if cur_max > max_dim:
                sc = float(max_dim) / float(cur_max)
                bgr = cv2.resize(
                    bgr, (max(2, int(round(w * sc))), max(2, int(round(h * sc)))),
                    interpolation=cv2.INTER_AREA,
                )
        # Skin micro-detail is strongest in Blue/Green channels (Red scatters flat under skin)
        ch = np.clip(
            0.65 * bgr[:, :, 0].astype(np.float32) + 0.35 * bgr[:, :, 1].astype(np.float32),
            0.0, 255.0,
        ).astype(np.uint8)
        ch = cv2.bilateralFilter(ch, 5, 18, 18)
        cl = cv2.createCLAHE(clipLimit=3.2, tileGridSize=(8, 8)).apply(ch)
        blur = cv2.GaussianBlur(cl, (0, 0), 1.6)
        return cv2.addWeighted(cl, 1.35, blur, -0.35, 0)

    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    if max_dim and max_dim > 0:
        h, w = gray.shape[:2]
        cur_max = max(h, w)
        if cur_max > max_dim:
            sc = float(max_dim) / float(cur_max)
            gray = cv2.resize(
                gray, (max(2, int(round(w * sc))), max(2, int(round(h * sc)))),
                interpolation=cv2.INTER_AREA,
            )

    if enhance_mode == "high_contrast":
        gray = cv2.bilateralFilter(gray, 5, 15, 15)
        lo, hi = np.percentile(gray, (2.0, 98.0))
        if hi > lo + 1.0:
            gray = np.clip((gray.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0.0, 255.0).astype(np.uint8)
        return cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(gray)

    return _CLAHE.apply(gray)


def resolve_mask_path_for_frame(
    mask_base_path: str, frame: int, strict_sequence: bool = False
) -> Optional[str]:
    """Resolve 2D occlusion mask path for `frame` (supports numbered sequences or a static mask)."""
    if not mask_base_path:
        return None
    directory, filename = os.path.split(mask_base_path)
    stem, ext = os.path.splitext(filename)
    matches = list(re.finditer(r"(\d+)", stem))
    if matches:
        m = matches[-1]
        pad = len(m.group(1))
        num_str = f"{int(frame):0{pad}d}" if frame >= 0 else str(int(frame))
        candidate = os.path.join(directory, stem[:m.start()] + num_str + stem[m.end():] + ext)
        if os.path.isfile(candidate):
            return candidate
        if strict_sequence:
            return None
    return mask_base_path if os.path.isfile(mask_base_path) else None


def load_2d_occlusion_mask(
    mask_base_path: str,
    frame: int,
    img_w: int,
    img_h: int,
    invert: bool = False,
    strict_sequence: bool = False,
) -> Optional[np.ndarray]:
    """Load 2D mask as uint8 (255 = occluded/ignored, 0 = valid).

    Supports BOTH:
      - Standard B&W matte (white > 127 = occluded), AND
      - RGBA PNG/TGA/TIF with Alpha channel (opaque alpha > 127 = occluded).
    """
    path = resolve_mask_path_for_frame(mask_base_path, frame, strict_sequence=strict_sequence)
    if not path:
        return None
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None

    # Use Alpha channel automatically if image has 4 channels and non-trivial alpha
    if raw.ndim == 3 and raw.shape[2] == 4 and int(raw[:, :, 3].min()) < 250:
        m = raw[:, :, 3]
    elif raw.ndim == 3:
        m = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        m = raw

    # Normalize 16-bit/float masks to 8-bit
    if m.dtype != np.uint8:
        max_v = float(m.max()) if m.size else 1.0
        scale = 255.0 / max_v if max_v > 0 else 1.0
        m = np.clip(m * scale, 0, 255).astype(np.uint8)

    if m.shape[1] != img_w or m.shape[0] != img_h:
        m = cv2.resize(m, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
    if invert:
        return np.where(m <= 127, 255, 0).astype(np.uint8)
    return np.where(m > 127, 255, 0).astype(np.uint8)


def get_image_plate_intrinsics(camera_transform: str, img_w: int, img_h: int) -> np.ndarray:
    """Compute exact 3x3 OpenCV intrinsic matrix K for the camera's image plate resolution."""
    cam_shapes = cmds.listRelatives(camera_transform, shapes=True, type="camera", fullPath=True) or []
    if not cam_shapes:
        raise ValueError(f"Camera shape not found for {camera_transform}")
    cam = cam_shapes[0]

    focal_mm = float(cmds.getAttr(f"{cam}.focalLength"))
    h_ap_mm = float(cmds.getAttr(f"{cam}.horizontalFilmAperture")) * 25.4
    v_ap_mm = float(cmds.getAttr(f"{cam}.verticalFilmAperture")) * 25.4
    h_off_mm = float(cmds.getAttr(f"{cam}.horizontalFilmOffset")) * 25.4
    v_off_mm = float(cmds.getAttr(f"{cam}.verticalFilmOffset")) * 25.4
    film_fit = int(cmds.getAttr(f"{cam}.filmFit"))

    img_aspect = float(img_w) / float(img_h)
    film_aspect = h_ap_mm / v_ap_mm

    use_horiz = (
        film_fit == 1
        or (film_fit == 0 and img_aspect >= film_aspect)
        or (film_fit == 3 and img_aspect < film_aspect)
    )
    if use_horiz:
        fx = (focal_mm / h_ap_mm) * float(img_w)
        fy = fx
    else:
        fy = (focal_mm / v_ap_mm) * float(img_h)
        fx = fy

    cx = float(img_w) * 0.5 - (h_off_mm / h_ap_mm) * float(img_w)
    cy = float(img_h) * 0.5 + (v_off_mm / v_ap_mm) * float(img_h)

    return np.array([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# Feature-Guided Surface Point Extraction (Image Corners -> 3D Mesh Raycast)
# ---------------------------------------------------------------------------

def _build_mesh_mask(
    mesh_transform: str,
    camera_transform: str,
    K_img: np.ndarray,
    img_w: int,
    img_h: int,
    erode_px: int = 8,
    excluded_faces: Optional[List[int]] = None,
    force_full_res: bool = False,
    override_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """Rasterize projected front-facing mesh silhouette into a binary uint8 mask (fast for heavy >20k meshes)."""
    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)

    pts = fn_mesh.getPoints(om2.MSpace.kObject)
    if len(pts) == 0:
        return np.zeros((img_h, img_w), dtype=np.uint8)

    scale = camera_utils.get_mesh_scale(mesh_transform)
    if override_pose is not None:
        R_cv, t_cv = override_pose[0], override_pose[1].reshape(3, 1)
    else:
        R_cv, t_cv = camera_utils.get_object_to_cv_cam(mesh_transform, camera_transform)

    # C-speed bulk vertex extraction from MPointArray
    pts_np = np.asarray(pts, dtype=np.float64)[:, :3] * scale
    pts_cv = (R_cv @ pts_np.T) + t_cv  # (3, N)

    tri_idx, tri_face_ids = _get_cached_mesh_topology(fn_mesh, mesh_dag)
    if len(tri_idx) == 0:
        return np.zeros((img_h, img_w), dtype=np.uint8)

    z = pts_cv[2, :]
    valid = z > 1e-4
    tri_valid = valid[tri_idx[:, 0]] & valid[tri_idx[:, 1]] & valid[tri_idx[:, 2]]

    if excluded_faces:
        excl_arr = np.asarray(excluded_faces, dtype=np.int32)
        tri_valid = tri_valid & (~np.isin(tri_face_ids, excl_arr))

    tri_idx = tri_idx[tri_valid]
    if len(tri_idx) == 0:
        return np.zeros((img_h, img_w), dtype=np.uint8)

    # Vectorized 3D backface culling in camera space (~50% reduction on closed heavy meshes)
    p0_cv = pts_cv[:, tri_idx[:, 0]].T
    p1_cv = pts_cv[:, tri_idx[:, 1]].T
    p2_cv = pts_cv[:, tri_idx[:, 2]].T
    tri_cross = np.cross(p1_cv - p0_cv, p2_cv - p0_cv)
    front_mask = np.sum(tri_cross * (-p0_cv), axis=1) > 0.0
    if int(np.sum(front_mask)) >= max(1, int(0.15 * len(tri_idx))):
        tri_idx = tri_idx[front_mask]

    # Rasterize at half-res for large plates (much faster on >20k poly meshes) unless full-res requested
    m_scale = 1.0 if (force_full_res or max(img_w, img_h) < 1000) else 0.5
    m_scale = 0.5 if max(img_w, img_h) >= 1000 else 1.0
    mw = max(1, int(round(img_w * m_scale)))
    mh = max(1, int(round(img_h * m_scale)))

    z_safe = np.where(valid, z, 1.0)
    u = np.where(valid, (K_img[0, 0] * (pts_cv[0, :] / z_safe) + K_img[0, 2]) * m_scale, -1000.0)
    v = np.where(valid, (K_img[1, 1] * (pts_cv[1, :] / z_safe) + K_img[1, 2]) * m_scale, -1000.0)

    ux = u[tri_idx]  # (T, 3)
    vy = v[tri_idx]  # (T, 3)
    min_x = ux.min(axis=1)
    max_x = ux.max(axis=1)
    min_y = vy.min(axis=1)
    max_y = vy.max(axis=1)

    on_screen = (max_x >= 0.0) & (min_x < float(mw)) & (max_y >= 0.0) & (min_y < float(mh))
    if not np.any(on_screen):
        return np.zeros((img_h, img_w), dtype=np.uint8)

    ux = ux[on_screen]
    vy = vy[on_screen]
    span = np.maximum(max_x[on_screen] - min_x[on_screen], max_y[on_screen] - min_y[on_screen])

    mask_small = np.zeros((mh, mw), dtype=np.uint8)
    tiny = span <= 3.0
    if np.any(tiny):
        # Fast vectorized NumPy splat for sub-3px dense mesh triangles + centroid
        tx_t = ux[tiny]
        ty_t = vy[tiny]
        cx_t = tx_t.mean(axis=1, keepdims=True)
        cy_t = ty_t.mean(axis=1, keepdims=True)
        all_x = np.clip(np.round(np.hstack([tx_t, cx_t])).astype(np.int32).ravel(), 0, mw - 1)
        all_y = np.clip(np.round(np.hstack([ty_t, cy_t])).astype(np.int32).ravel(), 0, mh - 1)
        mask_small[all_y, all_x] = 255
        mask_small = cv2.morphologyEx(mask_small, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))

    large = ~tiny
    if np.any(large):
        polys = np.stack([ux[large], vy[large]], axis=-1)
        dx1 = polys[:, 1, 0] - polys[:, 0, 0]
        dy1 = polys[:, 1, 1] - polys[:, 0, 1]
        dx2 = polys[:, 2, 0] - polys[:, 0, 0]
        dy2 = polys[:, 2, 1] - polys[:, 0, 1]
        area = dx1 * dy2 - dy1 * dx2
        polys_int = np.round(polys[np.abs(area) > 0.25]).astype(np.int32)
        for tri in polys_int:
            cv2.fillConvexPoly(mask_small, tri, 255)

    mask = (
        cv2.resize(mask_small, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
        if m_scale < 1.0
        else mask_small
    )

    if erode_px > 0:
        ksize = erode_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        eroded = cv2.erode(mask, kernel)
        if cv2.countNonZero(eroded) > 200:
            mask = eroded

    return mask


def _prepare_3d_blockers(occlusion_meshes: List[str], mesh_transform: str, M_cam_world: np.ndarray):
    """Precompute MFnMesh, BVH accel params & ray-transform matrices for active 3D occlusion blocker meshes."""
    blockers = []
    for b_name in occlusion_meshes:
        if not b_name or b_name == mesh_transform or not cmds.objExists(b_name):
            continue
        try:
            b_dag = camera_utils.get_mesh_shape_dag(b_name)
            fn_b = om2.MFnMesh(b_dag)
            b_accel = fn_b.autoUniformGridParams()
            M_b_world = camera_utils.mmatrix_to_col_np(b_dag.inclusiveMatrix())
            M_b_inv = camera_utils.mmatrix_to_col_np(b_dag.inclusiveMatrixInverse())
            M_cam_to_b = M_b_inv @ M_cam_world
            orig_b = M_cam_to_b[:3, 3]
            orig_fp = om2.MFloatPoint(float(orig_b[0]), float(orig_b[1]), float(orig_b[2]))
            blockers.append((fn_b, b_accel, M_cam_to_b, M_b_world, orig_fp))
        except Exception:
            continue
    return blockers


def raycast_2d_points_to_mesh(
    pts_2d: np.ndarray,
    mesh_transform: str,
    camera_transform: str,
    K_img: np.ndarray,
    excluded_faces: Optional[List[int]] = None,
    occlusion_meshes: Optional[List[str]] = None,
    dist_coeffs: Optional[np.ndarray] = None,
    min_ndotv: float = 0.22,
    return_normals: bool = False,
    override_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
):
    """Raycast 2D image coordinates onto `mesh_transform` and return 3D scaled object points + valid indices."""
    pts_arr = np.asarray(pts_2d, dtype=np.float64).reshape(-1, 2)
    if len(pts_arr) == 0:
        empty_obj = np.empty((0, 3), dtype=np.float64)
        empty_img = np.empty((0, 2), dtype=np.float64)
        empty_idx = np.empty((0,), dtype=np.int32)
        if return_normals:
            return empty_obj, empty_img, empty_idx, np.empty((0, 3), dtype=np.float64)
        return empty_obj, empty_img, empty_idx

    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)
    mesh_accel = fn_mesh.autoUniformGridParams()
    scale = camera_utils.get_mesh_scale(mesh_transform)
    excluded_set = set(excluded_faces) if excluded_faces else set()

    M_cam_world = camera_utils.get_world_matrix_col(camera_transform)
    if override_pose is not None:
        T_cv = np.eye(4, dtype=np.float64)
        T_cv[:3, :3] = override_pose[0]
        T_cv[:3, 3] = override_pose[1].reshape(3)
        scale_mat = np.diag([scale[0], scale[1], scale[2], 1.0])
        M_mesh_world = M_cam_world @ camera_utils.MAYA_TO_CV_CAM @ T_cv @ scale_mat
        M_mesh_inv = np.linalg.inv(M_mesh_world)
    else:
        M_mesh_world = camera_utils.mmatrix_to_col_np(mesh_dag.inclusiveMatrix())
        M_mesh_inv = camera_utils.mmatrix_to_col_np(mesh_dag.inclusiveMatrixInverse())
    M_cam_to_local = M_mesh_inv @ M_cam_world

    cam_origin_world = M_cam_world[:3, 3]
    cam_origin_local = M_cam_to_local[:3, 3]
    local_origin_fp = om2.MFloatPoint(
        float(cam_origin_local[0]), float(cam_origin_local[1]), float(cam_origin_local[2])
    )

    blockers = _prepare_3d_blockers(occlusion_meshes or [], mesh_transform, M_cam_world)

    rays_xy = camera_utils.undistort_pixels_to_rays(pts_arr, K_img, dist_coeffs)
    rays_maya_cam = np.column_stack([rays_xy[:, 0], -rays_xy[:, 1], np.full(len(rays_xy), -1.0)])
    rays_local = (M_cam_to_local[:3, :3] @ rays_maya_cam.T).T
    norms = np.linalg.norm(rays_local, axis=1, keepdims=True)
    valid_ray = norms[:, 0] > 1e-8
    rays_local = np.divide(rays_local, np.where(norms > 1e-8, norms, 1.0))

    obj_pts: List[List[float]] = []
    img_pts: List[List[float]] = []
    valid_indices: List[int] = []
    obj_normals: List[List[float]] = []

    for i in range(len(pts_arr)):
        if not valid_ray[i]:
            continue
        u, v = float(pts_arr[i, 0]), float(pts_arr[i, 1])
        rl = rays_local[i]
        local_dir_fv = om2.MFloatVector(float(rl[0]), float(rl[1]), float(rl[2]))

        hit = fn_mesh.closestIntersection(
            local_origin_fp, local_dir_fv, om2.MSpace.kObject, 1e6, False,
            accelParams=mesh_accel,
        )
        if hit is None:
            continue
        hit_pt, hit_param, hit_face, *_ = hit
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
                    om2.MSpace.kObject,
                    1e6,
                    False,
                    accelParams=b_accel,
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

        n_vec = [0.0, 0.0, 1.0]
        try:
            face_n = fn_mesh.getPolygonNormal(hit_face, om2.MSpace.kObject)
            face_n.normalize()
            if min_ndotv > -0.99:
                ndotv = -(
                    face_n.x * local_dir_fv.x
                    + face_n.y * local_dir_fv.y
                    + face_n.z * local_dir_fv.z
                )
                if ndotv < min_ndotv:
                    continue
            if return_normals:
                nx = float(face_n.x) / max(1e-6, float(scale[0]))
                ny = float(face_n.y) / max(1e-6, float(scale[1]))
                nz = float(face_n.z) / max(1e-6, float(scale[2]))
                nn = (nx * nx + ny * ny + nz * nz) ** 0.5
                if nn > 1e-8:
                    n_vec = [nx / nn, ny / nn, nz / nn]
        except Exception:
            pass

        obj_pts.append([
            float(hit_pt.x * scale[0]),
            float(hit_pt.y * scale[1]),
            float(hit_pt.z * scale[2]),
        ])
        img_pts.append([u, v])
        valid_indices.append(i)
        if return_normals:
            obj_normals.append(n_vec)

    out_obj = np.array(obj_pts, dtype=np.float64) if obj_pts else np.empty((0, 3), dtype=np.float64)
    out_img = np.array(img_pts, dtype=np.float64) if img_pts else np.empty((0, 2), dtype=np.float64)
    out_idx = np.array(valid_indices, dtype=np.int32)
    if return_normals:
        out_nrm = np.array(obj_normals, dtype=np.float64) if obj_normals else np.empty((0, 3), dtype=np.float64)
        return out_obj, out_img, out_idx, out_nrm
    return out_obj, out_img, out_idx


def sample_feature_mesh_points(
    mesh_transform: str,
    camera_transform: str,
    gray_img: np.ndarray,
    K_img: np.ndarray,
    max_features: int = 320,
    excluded_faces: Optional[List[int]] = None,
    occ_mask_2d: Optional[np.ndarray] = None,
    occlusion_meshes: Optional[List[str]] = None,
    dist_coeffs: Optional[np.ndarray] = None,
    override_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect high-contrast visual corners inside the unmasked mesh silhouette and raycast onto 3D mesh."""
    img_h, img_w = gray_img.shape[:2]
    mask = _build_mesh_mask(
        mesh_transform, camera_transform, K_img, img_w, img_h,
        erode_px=8, excluded_faces=excluded_faces, override_pose=override_pose,
    )

    # 2D Occlusion Mask: zero out masked/occluded pixels before corner detection
    if occ_mask_2d is not None:
        mask[occ_mask_2d > 0] = 0

    corners = cv2.goodFeaturesToTrack(
        gray_img,
        maxCorners=max_features,
        qualityLevel=0.01,
        minDistance=8,
        mask=mask,
        blockSize=7,
        useHarrisDetector=False,
    )

    excluded_set = set(excluded_faces) if excluded_faces else set()
    obj_pts = np.empty((0, 3), dtype=np.float64)
    img_pts = np.empty((0, 2), dtype=np.float64)

    if corners is not None and len(corners) > 0:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 25, 0.01)
        corners = cv2.cornerSubPix(gray_img, corners, (5, 5), (-1, -1), criteria)
        obj_pts, img_pts, _valid = raycast_2d_points_to_mesh(
            corners.reshape(-1, 2),
            mesh_transform,
            camera_transform,
            K_img,
            excluded_faces=excluded_faces,
            occlusion_meshes=occlusion_meshes,
            dist_coeffs=dist_coeffs,
            min_ndotv=0.22,
            return_normals=False,
            override_pose=override_pose,
        )

    if len(obj_pts) < 25 and not excluded_set and occ_mask_2d is None:
        v_obj, v_img = sample_visible_mesh_points(
            mesh_transform, camera_transform, K_img, img_w, img_h, max_points=120
        )
        if len(v_obj) > 0:
            if len(obj_pts) > 0:
                return np.vstack([obj_pts, v_obj]), np.vstack([img_pts, v_img])
            return v_obj, v_img

    return obj_pts, img_pts


def sample_visible_mesh_points(
    mesh_transform: str,
    camera_transform: str,
    K_img: np.ndarray,
    img_w: int,
    img_h: int,
    max_points: int = 200,
    margin_px: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fallback sampler: visible, unoccluded, front-facing mesh vertices (vectorized + BVH)."""
    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)
    mesh_accel = fn_mesh.autoUniformGridParams()

    pts = fn_mesh.getPoints(om2.MSpace.kObject)
    normals = fn_mesh.getVertexNormals(False, om2.MSpace.kObject)
    num_verts = len(pts)
    if num_verts == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    step = max(1, num_verts // (max_points * 2))
    indices = np.arange(0, num_verts, step, dtype=np.int32)

    pts_sub = np.asarray(pts, dtype=np.float64)[indices, :3]
    nrm_sub = np.asarray(normals, dtype=np.float64)[indices, :3]

    M_cam_world = camera_utils.get_world_matrix_col(camera_transform)
    cam_world_pos = om2.MPoint(M_cam_world[0, 3], M_cam_world[1, 3], M_cam_world[2, 3])
    mesh_inv = mesh_dag.inclusiveMatrixInverse()
    cam_local = cam_world_pos * mesh_inv
    cam_local_np = np.array([cam_local.x, cam_local.y, cam_local.z], dtype=np.float64)
    cam_local_fp = om2.MFloatPoint(cam_local)

    to_cam = cam_local_np - pts_sub
    dists = np.linalg.norm(to_cam, axis=1)
    valid = dists > 1e-5
    to_cam_unit = np.divide(to_cam, np.where(valid[:, None], dists[:, None], 1.0))
    ndotv = np.sum(to_cam_unit * nrm_sub, axis=1)
    valid &= ndotv >= 0.25

    R_cv, t_cv = camera_utils.get_object_to_cv_cam(mesh_transform, camera_transform)
    scale = camera_utils.get_mesh_scale(mesh_transform)
    pts_scaled = pts_sub * scale
    p_cv = (R_cv @ pts_scaled.T) + t_cv  # (3, K)
    z = p_cv[2, :]
    valid &= z > 1e-4
    z_safe = np.where(z > 1e-4, z, 1.0)
    u_all = K_img[0, 0] * (p_cv[0, :] / z_safe) + K_img[0, 2]
    v_all = K_img[1, 1] * (p_cv[1, :] / z_safe) + K_img[1, 2]
    valid &= (u_all >= margin_px) & (u_all < img_w - margin_px) & (v_all >= margin_px) & (v_all < img_h - margin_px)

    visible_obj: List[List[float]] = []
    visible_img: List[List[float]] = []
    for k in np.where(valid)[0]:
        dist = float(dists[k])
        p = pts_sub[k]
        ray_dir = om2.MFloatVector(p[0] - cam_local.x, p[1] - cam_local.y, p[2] - cam_local.z)
        ray_dir.normalize()
        hit = fn_mesh.closestIntersection(
            cam_local_fp, ray_dir, om2.MSpace.kObject, dist * 1.05, False,
            accelParams=mesh_accel,
        )
        if hit is not None:
            _hp, hit_param, hit_face, *_ = hit
            if hit_face >= 0 and hit_param < dist * 0.96:
                continue
        ps = pts_scaled[k]
        visible_obj.append([float(ps[0]), float(ps[1]), float(ps[2])])
        visible_img.append([float(u_all[k]), float(v_all[k])])
        if len(visible_obj) >= max_points:
            break

    return (
        np.array(visible_obj, dtype=np.float64) if visible_obj else np.empty((0, 3), dtype=np.float64),
        np.array(visible_img, dtype=np.float64) if visible_img else np.empty((0, 2), dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Robust Soft-L1 Pose Refinement & Frame-to-Frame Optical Flow Tracking
# ---------------------------------------------------------------------------

def _refine_pose_robust_lm(
    obj_pts: np.ndarray,
    img_pts: np.ndarray,
    K: np.ndarray,
    rvec_init: np.ndarray,
    tvec_init: np.ndarray,
    rvec_prev: np.ndarray,
    tvec_prev: np.ndarray,
    dist_coeffs: Optional[np.ndarray] = None,
    estimate_focal_step: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Refine PnP pose (and optional per-frame zoom focal scale) with Soft-L1 loss."""
    rp = rvec_prev.reshape(3)
    tp = tvec_prev.reshape(3)

    if estimate_focal_step:
        x0 = np.concatenate([rvec_init.reshape(3), tvec_init.reshape(3), [1.0]])

        def residuals(params: np.ndarray) -> np.ndarray:
            rv = params[:3]
            tv = params[3:6]
            f_sc = float(np.clip(params[6], 0.92, 1.08))
            K_t = K.copy()
            K_t[0, 0] *= f_sc
            K_t[1, 1] *= f_sc
            proj, _ = cv2.projectPoints(
                obj_pts, rv.reshape(3, 1), tv.reshape(3, 1), K_t, dist_coeffs
            )
            reproj = (proj.reshape(-1, 2) - img_pts).flatten()
            reg = np.array([
                (tv[2] - tp[2]) * 0.2,
                (rv[0] - rp[0]) * 0.25,
                (rv[1] - rp[1]) * 0.25,
                (rv[2] - rp[2]) * 0.25,
                (f_sc - 1.0) * 1.5,
            ], dtype=np.float64)
            return np.concatenate([reproj, reg])

        res = least_squares(residuals, x0, method="trf", loss="soft_l1", f_scale=1.0, max_nfev=45)
        f_scale = float(np.clip(res.x[6], 0.92, 1.08))
        return res.x[:3].reshape(3, 1), res.x[3:6].reshape(3, 1), f_scale

    x0 = np.concatenate([rvec_init.reshape(3), tvec_init.reshape(3)])

    def residuals(params: np.ndarray) -> np.ndarray:
        rv = params[:3]
        tv = params[3:6]
        proj, _ = cv2.projectPoints(
            obj_pts, rv.reshape(3, 1), tv.reshape(3, 1), K, dist_coeffs
        )
        reproj = (proj.reshape(-1, 2) - img_pts).flatten()
        reg = np.array([
            (tv[2] - tp[2]) * 0.15,
            (rv[0] - rp[0]) * 0.25,
            (rv[1] - rp[1]) * 0.25,
            (rv[2] - rp[2]) * 0.25,
        ], dtype=np.float64)
        return np.concatenate([reproj, reg])

    res = least_squares(residuals, x0, method="trf", loss="soft_l1", f_scale=1.0, max_nfev=40)
    return res.x[:3].reshape(3, 1), res.x[3:6].reshape(3, 1), 1.0


def _solve_step_pose(
    mesh_transform: str,
    camera_transform: str,
    gray_prev: np.ndarray,
    gray_next: np.ndarray,
    frame_prev: int,
    frame_next: int,
    fb_threshold_px: float = 0.85,
    ransac_reproj_px: float = 1.8,
    override_prev_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    track_mode: str = "object",
    pyr_prev: Optional[list] = None,
    pyr_next: Optional[list] = None,
    img_plane: Optional[str] = None,
    rigid_session=None,
) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray], float, int, str]:
    """Compute next-frame (R_next, t_next, focal_scale) using active Track Engine (XFeat/Silhouette/LK)."""
    state = state_mod.GeoTrackerState.instance()
    engine = str(getattr(state, "track_engine", "hybrid_xfeat") or "hybrid_xfeat")
    if engine != "lk":
        from maya_geotracker import rigid_tracker
        ip = img_plane or get_camera_image_plane(camera_transform)
        return rigid_tracker.solve_rigid_step_pose(
            mesh_transform,
            camera_transform,
            gray_prev,
            gray_next,
            frame_prev,
            frame_next,
            override_prev_pose=override_prev_pose,
            track_mode=track_mode,
            img_plane=ip,
            session=rigid_session,
        )

    img_h, img_w = gray_prev.shape[:2]

    cmds.currentTime(frame_prev, edit=True)
    if override_prev_pose is not None:
        camera_utils.apply_cv_pose(
            mesh_transform, camera_transform, override_prev_pose[0], override_prev_pose[1], track_mode=track_mode
        )
    K_prev = get_image_plate_intrinsics(camera_transform, img_w, img_h)
    R_prev, t_prev = camera_utils.get_object_to_cv_cam(mesh_transform, camera_transform)

    dist_coeffs = camera_utils.get_dist_coeffs(state.lens_k1, state.lens_k2)
    occ_prev = (
        load_2d_occlusion_mask(
            state.mask_2d_path,
            frame_prev,
            img_w,
            img_h,
            invert=state.mask_2d_invert,
            strict_sequence=state.mask_2d_sequence_mode,
        )
        if state.mask_2d_path else None
    )

    obj_pts, img_pts_prev = sample_feature_mesh_points(
        mesh_transform,
        camera_transform,
        gray_prev,
        K_prev,
        max_features=320,
        excluded_faces=state.excluded_faces,
        occ_mask_2d=occ_prev,
        occlusion_meshes=state.occlusion_meshes,
        dist_coeffs=dist_coeffs,
    )
    if len(obj_pts) < 6:
        return False, None, None, 1.0, 0, f"Frame {frame_prev}->{frame_next}: Too few unmasked features ({len(obj_pts)})."

    p0 = img_pts_prev.reshape(-1, 1, 2).astype(np.float32)
    win_sz = _LK_WIN_SIZE if img_w >= 1200 else (21, 21)
    lk_params = dict(
        winSize=win_sz,
        maxLevel=_LK_MAX_LEVEL,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, 0.005),
    )

    p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray_next, p0, None, **lk_params)
    if p1 is None or st_fwd is None:
        return False, None, None, 1.0, 0, f"Frame {frame_prev}->{frame_next}: Optical flow failed."

    p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray_next, gray_prev, p1, None, **lk_params)
    if p0_back is None or st_bwd is None:
        return False, None, None, 1.0, 0, f"Frame {frame_prev}->{frame_next}: Backward flow failed."

    fb_err = np.linalg.norm((p0 - p0_back).reshape(-1, 2), axis=1)
    good_mask = (st_fwd.flatten() == 1) & (st_bwd.flatten() == 1) & (fb_err < fb_threshold_px)

    if int(np.sum(good_mask)) < 10:
        good_mask = (st_fwd.flatten() == 1) & (st_bwd.flatten() == 1) & (fb_err < 2.0)

    if state.mask_2d_path:
        occ_next = load_2d_occlusion_mask(
            state.mask_2d_path,
            frame_next,
            img_w,
            img_h,
            invert=state.mask_2d_invert,
            strict_sequence=state.mask_2d_sequence_mode,
        )
        if occ_next is not None:
            pts_next_2d = p1.reshape(-1, 2)
            for idx_pt in range(len(good_mask)):
                if not good_mask[idx_pt]:
                    continue
                ux = int(round(pts_next_2d[idx_pt, 0]))
                vy = int(round(pts_next_2d[idx_pt, 1]))
                if 0 <= ux < img_w and 0 <= vy < img_h and occ_next[vy, ux] > 0:
                    good_mask[idx_pt] = False

    good_obj = obj_pts[good_mask]
    good_img_next = p1.reshape(-1, 2)[good_mask].astype(np.float64)

    if len(good_obj) < 6:
        return False, None, None, 1.0, len(good_obj), (
            f"Frame {frame_prev}->{frame_next}: Only {len(good_obj)} consistent features."
        )

    cmds.currentTime(frame_next, edit=True)
    K_next = get_image_plate_intrinsics(camera_transform, img_w, img_h)

    rvec_prev, _ = cv2.Rodrigues(R_prev)
    tvec_prev = t_prev.reshape(3, 1).copy()

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        good_obj,
        good_img_next,
        K_next,
        dist_coeffs,
        rvec=rvec_prev.copy(),
        tvec=tvec_prev.copy(),
        useExtrinsicGuess=True,
        iterationsCount=300,
        reprojectionError=ransac_reproj_px,
        confidence=0.995,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or inliers is None or len(inliers) < 4:
        return False, None, None, 1.0, 0, f"Frame {frame_prev}->{frame_next}: PnP RANSAC failed."

    inlier_idx = inliers.flatten()
    f_scale = 1.0
    try:
        rvec, tvec, f_scale = _refine_pose_robust_lm(
            good_obj[inlier_idx],
            good_img_next[inlier_idx],
            K_next,
            rvec,
            tvec,
            rvec_prev,
            tvec_prev,
            dist_coeffs=dist_coeffs,
            estimate_focal_step=bool(state.track_focal_length),
        )
    except Exception:
        pass

    R_next, _ = cv2.Rodrigues(rvec)
    state.frame_confidence[int(frame_next)] = (int(len(inlier_idx)), int(len(good_obj)))
    return True, R_next, tvec, f_scale, int(len(inlier_idx)), (
        f"Tracked {frame_prev}->{frame_next} ({len(inlier_idx)}/{len(good_obj)} sharp features)"
    )


def _apply_and_key_focal_scale(camera_transform: str, f_scale: float, frame: int) -> None:
    if abs(f_scale - 1.0) <= 1e-5:
        return
    cam_shapes = cmds.listRelatives(camera_transform, shapes=True, type="camera", fullPath=True) or []
    if not cam_shapes:
        return
    cam_s = cam_shapes[0]
    old_fl = float(cmds.getAttr(f"{cam_s}.focalLength"))
    new_fl = float(np.clip(old_fl * f_scale, 14.0, 250.0))
    cmds.setAttr(f"{cam_s}.focalLength", new_fl)
    cmds.setKeyframe(cam_s, attribute="focalLength", time=frame, value=new_fl)


def track_step(
    mesh_transform: str,
    camera_transform: str,
    gray_prev: np.ndarray,
    gray_next: np.ndarray,
    frame_prev: int,
    frame_next: int,
    track_mode: str = "object",
    pyr_prev: Optional[list] = None,
    pyr_next: Optional[list] = None,
    img_plane: Optional[str] = None,
    rigid_session=None,
) -> Tuple[bool, int, str]:
    with _suspend_viewport_refresh():
        ok, R_next, t_next, f_scale, n_inliers, msg = _solve_step_pose(
            mesh_transform,
            camera_transform,
            gray_prev,
            gray_next,
            frame_prev,
            frame_next,
            track_mode=track_mode,
            pyr_prev=pyr_prev,
            pyr_next=pyr_next,
            img_plane=img_plane,
            rigid_session=rigid_session,
        )
        if not ok or R_next is None or t_next is None:
            return False, n_inliers, msg
        if state_mod.GeoTrackerState.instance().track_focal_length:
            _apply_and_key_focal_scale(camera_transform, f_scale, frame_next)
        animated_node = camera_utils.apply_cv_pose(
            mesh_transform, camera_transform, R_next, t_next, track_mode=track_mode
        )
        attrs = ["tx", "ty", "tz", "rx", "ry", "rz"]
        cmds.setKeyframe(animated_node, attribute=attrs)
        try:
            cmds.keyframe(animated_node, attribute=attrs, time=(frame_next, frame_next), edit=True, tickDrawSpecial=False)
        except Exception:
            pass
    return True, n_inliers, msg


def track_range(
    start_frame: int,
    end_frame: int,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[bool, str]:
    """Track `state.mesh_transform` from `start_frame` to `end_frame` (forward or backward)."""
    state = state_mod.GeoTrackerState.instance()
    mesh = state.mesh_transform
    cam = state.camera_transform

    if not mesh or not cmds.objExists(mesh) or not cam or not cmds.objExists(cam):
        return False, "Select a valid Target Mesh and Camera first."

    img_plane = get_camera_image_plane(cam)
    if not img_plane:
        return False, f"No Image Plane found on camera '{cam}'. Load an image sequence first."

    step = 1 if end_frame >= start_frame else -1
    frames = list(range(start_frame, end_frame + step, step))
    if len(frames) < 2:
        return False, "Need at least 2 frames to track."

    mode = state.track_mode
    target_node = state.active_target_node()
    cmds.currentTime(start_frame, edit=True)
    cmds.setKeyframe(target_node, attribute=["tx", "ty", "tz", "rx", "ry", "rz"])
    if state.track_focal_length:
        cam_shapes = cmds.listRelatives(cam, shapes=True, type="camera", fullPath=True) or []
        if cam_shapes:
            cmds.setKeyframe(cam_shapes[0], attribute="focalLength", time=start_frame)

    gray_prev, pyr_prev, err_msg = _get_frame_gray_and_pyramid(img_plane, frames[0])
    if gray_prev is None:
        return False, err_msg or f"Cannot read frame {frames[0]}."

    state.tracking_active = True
    state.cancel_tracking = False
    state.notify()

    tracked_count = 0
    total_steps = len(frames) - 1
    rigid_session = None
    if str(getattr(state, "track_engine", "hybrid_xfeat")) != "lk":
        from maya_geotracker import rigid_tracker
        rigid_session = rigid_tracker.RigidTrackSession()

    try:
        for i in range(total_steps):
            if state.cancel_tracking:
                return True, f"Tracking stopped at frame {frames[i]} ({tracked_count} frames tracked)."

            f_prev = frames[i]
            f_next = frames[i + 1]

            gray_next, pyr_next, err_msg = _get_frame_gray_and_pyramid(img_plane, f_next)
            if gray_next is None:
                return False, f"Stopped: {err_msg}"

            ok, _inliers, msg = track_step(
                mesh, cam, gray_prev, gray_next, f_prev, f_next,
                track_mode=mode, pyr_prev=pyr_prev, pyr_next=pyr_next,
                img_plane=img_plane, rigid_session=rigid_session,
            )
            if ok:
                try:
                    omui2.M3dView.active3dView().refresh(False, True)
                except Exception:
                    pass
            state.last_status = msg
            if progress_cb:
                progress_cb(i + 1, total_steps, msg)

            if not ok:
                return False, msg

            tracked_count += 1
            gray_prev, pyr_prev = gray_next, pyr_next
    finally:
        state.tracking_active = False
        state.cancel_tracking = False
        state.notify()

    return True, f"Tracked {tracked_count} frame(s) ({start_frame} -> {end_frame})."


# ---------------------------------------------------------------------------
# Bidirectional Refine Between Pin Keyframes (Zero-Drift SLERP Blending)
# ---------------------------------------------------------------------------

def refine_between_pin_keyframes(
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[bool, str]:
    """Eliminate drift between every consecutive pair of Pin Keyframes via Forward + Backward SLERP blend."""
    state = state_mod.GeoTrackerState.instance()
    mesh = state.mesh_transform
    cam = state.camera_transform

    if not mesh or not cmds.objExists(mesh) or not cam or not cmds.objExists(cam):
        return False, "Select a valid Target Mesh and Camera first."

    pinned = state.get_pinned_frames()
    if len(pinned) < 2:
        return False, "Need at least 2 Pin Keyframes (e.g. Frame 1 and Frame 60) to Refine between them."

    img_plane = get_camera_image_plane(cam)
    if not img_plane:
        return False, f"No Image Plane found on camera '{cam}'."

    state.tracking_active = True
    state.cancel_tracking = False
    state.notify()

    try:
        with _suspend_viewport_refresh():
            # Snapshot exact keyed poses at all Pin Keyframes before refining
            pinned_poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            for pf in pinned:
                cmds.currentTime(pf, edit=True)
                pinned_poses[pf] = camera_utils.get_object_to_cv_cam(mesh, cam)

        total_ops = sum(max(0, pinned[i + 1] - pinned[i] - 1) * 2 for i in range(len(pinned) - 1))
        done_ops = 0

        for seg_idx in range(len(pinned) - 1):
            f_start = pinned[seg_idx]
            f_end = pinned[seg_idx + 1]
            span = f_end - f_start
            if span <= 1:
                continue

            # Fetch (gray, pyramid) from Analyze cache (instant!) or load once for this segment
            grays: Dict[int, np.ndarray] = {}
            pyrs: Dict[int, list] = {}
            for f in range(f_start, f_end + 1):
                g, pyr, err_msg = _get_frame_gray_and_pyramid(img_plane, f)
                if g is None:
                    return False, err_msg or f"Missing image for frame {f}."
                grays[f] = g
                pyrs[f] = pyr

            mode = state.track_mode
            use_rigid = str(getattr(state, "track_engine", "hybrid_xfeat")) != "lk"

            # Phase 1 & 2 (Forward & Backward passes): keep viewport redraws suspended for zero flicker
            with _suspend_viewport_refresh():
                if use_rigid:
                    from maya_geotracker import rigid_tracker
                    fwd_session = rigid_tracker.RigidTrackSession()
                else:
                    fwd_session = None

                fwd_poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {f_start: pinned_poses[f_start]}
                for f in range(f_start, f_end - 1):
                    if state.cancel_tracking:
                        return True, "Refine cancelled."
                    ok, R_n, t_n, _fsc, _inl, msg = _solve_step_pose(
                        mesh, cam, grays[f], grays[f + 1], f, f + 1,
                        override_prev_pose=fwd_poses[f], track_mode=mode,
                        pyr_prev=pyrs[f], pyr_next=pyrs[f + 1],
                        img_plane=img_plane, rigid_session=fwd_session,
                    )
                    if not ok or R_n is None or t_n is None:
                        return False, f"Forward refine failed at {f}->{f+1}: {msg}"
                    fwd_poses[f + 1] = (R_n, t_n)
                    done_ops += 1
                    if progress_cb:
                        progress_cb(done_ops, max(1, total_ops), f"[Refine Fwd] {msg}")

                bwd_session = rigid_tracker.RigidTrackSession() if use_rigid else None
                bwd_poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {f_end: pinned_poses[f_end]}
                for f in range(f_end, f_start + 1, -1):
                    if state.cancel_tracking:
                        return True, "Refine cancelled."
                    ok, R_n, t_n, _fsc, _inl, msg = _solve_step_pose(
                        mesh, cam, grays[f], grays[f - 1], f, f - 1,
                        override_prev_pose=bwd_poses[f], track_mode=mode,
                        pyr_prev=pyrs[f], pyr_next=pyrs[f - 1],
                        img_plane=img_plane, rigid_session=bwd_session,
                    )
                    if not ok or R_n is None or t_n is None:
                        return False, f"Backward refine failed at {f}->{f-1}: {msg}"
                    bwd_poses[f - 1] = (R_n, t_n)
                    done_ops += 1
                    if progress_cb:
                        progress_cb(done_ops, max(1, total_ops), f"[Refine Bwd] {msg}")

            # Phase 3: Smoothly blend Forward & Backward poses with Quaternion SLERP + clean live preview
            attrs = ["tx", "ty", "tz", "rx", "ry", "rz"]
            for f in range(f_start, f_end + 1):
                is_pin = (f == f_start or f == f_end)
                if f == f_start:
                    R_blend, t_blend = pinned_poses[f_start]
                elif f == f_end:
                    R_blend, t_blend = pinned_poses[f_end]
                else:
                    alpha = float(f - f_start) / float(span)
                    w = alpha * alpha * (3.0 - 2.0 * alpha)
                    R_f, t_f = fwd_poses[f]
                    R_b, t_b = bwd_poses[f]

                    t_blend = (1.0 - w) * t_f + w * t_b
                    slerp = Slerp([0.0, 1.0], Rotation.from_matrix([R_f, R_b]))
                    R_blend = slerp([w]).as_matrix()[0]

                with _suspend_viewport_refresh():
                    cmds.currentTime(f, edit=True)
                    animated_node = camera_utils.apply_cv_pose(mesh, cam, R_blend, t_blend, track_mode=mode)
                    cmds.setKeyframe(animated_node, attribute=attrs)
                    # Mark Pin Keyframes as special yellow/gold ticks on Maya's Time Slider!
                    try:
                        cmds.keyframe(animated_node, attribute=attrs, time=(f, f), edit=True, tickDrawSpecial=is_pin)
                    except Exception:
                        pass

                try:
                    omui2.M3dView.active3dView().refresh(False, True)
                except Exception:
                    pass
                if progress_cb:
                    progress_cb(done_ops, max(1, total_ops), f"[Refine Blend] Frame {f}/{f_end}")

            # Light 3-frame de-jitter pass inside the refined segment while keeping Pin Keyframes exact
            if span >= 5:
                with _suspend_viewport_refresh():
                    smooth_mesh_animation(
                        state.active_target_node(), f_start, f_end, window=3, preserve_pinned_frames=True
                    )
    finally:
        state.tracking_active = False
        state.cancel_tracking = False
        state.notify()
        try:
            omui2.M3dView.active3dView().refresh(False, True)
        except Exception:
            pass

    return True, f"Refined {len(pinned) - 1} segment(s) between Pin Keyframes {pinned}."


# ---------------------------------------------------------------------------
# Temporal Curve Smoothing
# ---------------------------------------------------------------------------

def smooth_mesh_animation(
    mesh_transform: str,
    start_frame: int,
    end_frame: int,
    window: int = 5,
    preserve_pinned_frames: bool = True,
) -> Tuple[bool, str]:
    """Apply Savitzky-Golay smoothing to T/R animation curves while preserving Pin Keyframes."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False, "No valid Target Mesh."

    f0, f1 = min(start_frame, end_frame), max(start_frame, end_frame)
    frames = list(range(f0, f1 + 1))
    n = len(frames)
    if n < 5:
        return False, "Need at least 5 frames to smooth."

    win = int(window)
    if win % 2 == 0:
        win += 1
    win = max(3, min(win, n if n % 2 == 1 else n - 1))
    poly = min(2, win - 1)

    pinned = set(state_mod.GeoTrackerState.instance().get_pinned_frames()) if preserve_pinned_frames else set()
    attrs = ["tx", "ty", "tz", "rx", "ry", "rz"]

    for attr in attrs:
        vals = np.array(
            [cmds.getAttr(f"{mesh_transform}.{attr}", time=f) for f in frames],
            dtype=np.float64,
        )
        if attr.startswith("r"):
            vals = np.rad2deg(np.unwrap(np.deg2rad(vals)))

        smoothed = savgol_filter(vals, window_length=win, polyorder=poly)

        for idx, f in enumerate(frames):
            if f in pinned:
                continue
            cmds.setKeyframe(mesh_transform, attribute=attr, time=f, value=float(smoothed[idx]))

    return True, f"Smoothed frames {f0}..{f1} (window={win}, preserved {len(pinned)} pin keyframes)."
