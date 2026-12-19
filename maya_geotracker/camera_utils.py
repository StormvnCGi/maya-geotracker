"""Camera intrinsics, Maya <-> OpenCV coordinate conversion, and mesh raycasting utilities."""

import json
import os
import re
from typing import Callable, Optional, Tuple
import numpy as np
import cv2

import maya.cmds as cmds
import maya.api.OpenMaya as om2
import maya.api.OpenMayaUI as omui2


# Coordinate conversion between Maya camera space (+X right, +Y up, -Z forward)
# and OpenCV camera space (+X right, +Y down, +Z forward).
# Det(S) = +1 (proper 180-deg rotation around X axis), S = S^-1 = S^T.
MAYA_TO_CV_CAM = np.diag([1.0, -1.0, -1.0, 1.0])


def get_dist_coeffs(k1: float = 0.0, k2: float = 0.0) -> Optional[np.ndarray]:
    """Return OpenCV 4-element radial distortion vector [k1, k2, 0, 0], or None if undistorted."""
    if abs(float(k1)) < 1e-7 and abs(float(k2)) < 1e-7:
        return None
    return np.array([float(k1), float(k2), 0.0, 0.0], dtype=np.float64)


def undistort_pixel_to_ray(u: float, v: float, K: np.ndarray, dist_coeffs: Optional[np.ndarray]) -> Tuple[float, float]:
    """Convert a (possibly distorted) OpenCV image pixel (u, v) to normalized undistorted ray (x, y)."""
    if dist_coeffs is None:
        return (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
    pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
    undist = cv2.undistortPoints(pt, K, dist_coeffs)
    return float(undist[0, 0, 0]), float(undist[0, 0, 1])


def undistort_pixels_to_rays(
    pts_2d: np.ndarray, K: np.ndarray, dist_coeffs: Optional[np.ndarray]
) -> np.ndarray:
    """Vectorized conversion of (N, 2) OpenCV image pixels to (N, 2) normalized undistorted rays."""
    pts = np.asarray(pts_2d, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return np.empty((0, 2), dtype=np.float64)
    if dist_coeffs is None:
        rx = (pts[:, 0] - K[0, 2]) / K[0, 0]
        ry = (pts[:, 1] - K[1, 2]) / K[1, 1]
        return np.column_stack([rx, ry])
    return cv2.undistortPoints(pts.reshape(-1, 1, 2), K, dist_coeffs).reshape(-1, 2)


def mmatrix_to_col_np(m: om2.MMatrix) -> np.ndarray:
    """Convert Maya row-major MMatrix (row-vector convention) to 4x4 column-vector NumPy matrix."""
    return np.array(m, dtype=np.float64).reshape((4, 4)).T


def col_np_to_mmatrix(mat: np.ndarray) -> om2.MMatrix:
    """Convert 4x4 column-vector NumPy matrix to Maya row-major MMatrix."""
    return om2.MMatrix(mat.T.flatten().tolist())


def get_dag_path(node_name: str) -> om2.MDagPath:
    sel = om2.MSelectionList()
    sel.add(node_name)
    return sel.getDagPath(0)


def get_mesh_shape_dag(mesh_transform: str) -> om2.MDagPath:
    dag = get_dag_path(mesh_transform)
    if dag.node().apiType() == om2.MFn.kTransform:
        dag.extendToShape()
    return dag


def get_camera_shape_dag(camera_name: str) -> om2.MDagPath:
    dag = get_dag_path(camera_name)
    if dag.node().apiType() == om2.MFn.kTransform:
        dag.extendToShape()
    return dag


def get_active_view() -> omui2.M3dView:
    return omui2.M3dView.active3dView()


def get_view_for_camera(camera_transform: str) -> omui2.M3dView:
    """Return the M3dView displaying `camera_transform`, or the active 3D view as fallback."""
    if camera_transform and cmds.objExists(camera_transform):
        target_cam_shape = get_camera_shape_dag(camera_transform).fullPathName()
        for i in range(omui2.M3dView.numberOf3dViews()):
            view = omui2.M3dView.get3dView(i)
            cam_dag = view.getCamera()
            if cam_dag.fullPathName() == target_cam_shape:
                return view
    return omui2.M3dView.active3dView()


def get_viewport_intrinsics(view: omui2.M3dView) -> Tuple[np.ndarray, int, int]:
    """Extract exact OpenCV 3x3 intrinsic matrix K for the given Maya M3dView.

    Returns:
        (K, width, height) where K maps OpenCV camera-space points to top-left pixel coords (u, v).
    """
    width = int(view.portWidth())
    height = int(view.portHeight())
    proj_m = view.projectionMatrix()
    P = mmatrix_to_col_np(proj_m)

    fx = P[0, 0] * width * 0.5
    fy = P[1, 1] * height * 0.5
    cx = (1.0 - P[0, 2]) * width * 0.5
    cy = (1.0 + P[1, 2]) * height * 0.5

    K = np.array([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return K, width, height


def vp_to_cv_pixel(vp_x: float, vp_y: float, height: int) -> Tuple[float, float]:
    """Convert Maya viewport bottom-left pixel (vp_x, vp_y) to OpenCV top-left (u, v)."""
    return float(vp_x), float(height) - float(vp_y)


def cv_pixel_to_vp(u: float, v: float, height: int) -> Tuple[float, float]:
    """Convert OpenCV top-left pixel (u, v) to Maya viewport bottom-left (vp_x, vp_y)."""
    return float(u), float(height) - float(v)


def vp_to_ray(vp_x: float, vp_y: float, K: np.ndarray, height: int) -> Tuple[float, float]:
    """Convert Maya viewport pixel (vp_x, vp_y) to normalized OpenCV camera plane coords (ray_x, ray_y)."""
    u, v = vp_to_cv_pixel(vp_x, vp_y, height)
    ray_x = (u - K[0, 2]) / K[0, 0]
    ray_y = (v - K[1, 2]) / K[1, 1]
    return float(ray_x), float(ray_y)


def ray_to_cv_pixel(ray_x: float, ray_y: float, K: np.ndarray) -> Tuple[float, float]:
    """Convert normalized OpenCV camera plane coords to OpenCV top-left pixel (u, v)."""
    u = ray_x * K[0, 0] + K[0, 2]
    v = ray_y * K[1, 1] + K[1, 2]
    return float(u), float(v)


def ray_to_vp(ray_x: float, ray_y: float, K: np.ndarray, height: int) -> Tuple[float, float]:
    """Convert normalized OpenCV camera plane coords to Maya viewport bottom-left (vp_x, vp_y)."""
    u, v = ray_to_cv_pixel(ray_x, ray_y, K)
    return cv_pixel_to_vp(u, v, height)


def get_world_matrix_col(node_name: str) -> np.ndarray:
    """Return 4x4 column-vector world matrix of a Maya DAG node."""
    dag = get_dag_path(node_name)
    return mmatrix_to_col_np(dag.inclusiveMatrix())


def get_mesh_scale(mesh_transform: str) -> np.ndarray:
    """Return the (sx, sy, sz) scale vector of `mesh_transform`."""
    dag = get_dag_path(mesh_transform)
    fn_xform = om2.MFnTransform(dag)
    s = fn_xform.scale()
    return np.array([
        float(s[0]) if abs(s[0]) > 1e-8 else 1.0,
        float(s[1]) if abs(s[1]) > 1e-8 else 1.0,
        float(s[2]) if abs(s[2]) > 1e-8 else 1.0,
    ], dtype=np.float64)


def get_object_to_cv_cam(mesh_transform: str, camera_transform: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return pure rigid (R_cv, t_cv) mapping *scaled* object points (local_pos * scale) to OpenCV camera space.

    Factoring out non-uniform scale ensures R_cv is strictly orthonormal (det = +1) for OpenCV PnP.
    """
    M_obj = get_world_matrix_col(mesh_transform)
    scale = get_mesh_scale(mesh_transform)
    inv_scale_mat = np.diag([1.0 / scale[0], 1.0 / scale[1], 1.0 / scale[2], 1.0])
    M_obj_rigid = M_obj @ inv_scale_mat

    M_cam = get_world_matrix_col(camera_transform)
    M_cam_inv = np.linalg.inv(M_cam)
    T_cv = MAYA_TO_CV_CAM @ M_cam_inv @ M_obj_rigid
    R_cv = T_cv[:3, :3].copy()
    # Re-orthonormalize via SVD to guard against numerical drift
    U, _S, Vt = np.linalg.svd(R_cv)
    R_cv = U @ Vt
    if np.linalg.det(R_cv) < 0:
        U[:, -1] *= -1.0
        R_cv = U @ Vt
    t_cv = T_cv[:3, 3:4].copy()
    return R_cv, t_cv


def apply_cv_pose_to_mesh(
    mesh_transform: str,
    camera_transform: str,
    R_cv: np.ndarray,
    t_cv: np.ndarray,
) -> None:
    """Apply OpenCV (R_cv, t_cv) pose back to Maya mesh_transform, preserving existing scale."""
    T_cv = np.eye(4, dtype=np.float64)
    T_cv[:3, :3] = R_cv
    T_cv[:3, 3] = t_cv.reshape(3)

    M_cam = get_world_matrix_col(camera_transform)
    M_obj_world = M_cam @ MAYA_TO_CV_CAM @ T_cv

    # Handle parent transform if mesh_transform is parented
    dag = get_dag_path(mesh_transform)
    parent_inv = mmatrix_to_col_np(dag.exclusiveMatrixInverse())
    M_local = parent_inv @ M_obj_world

    # Preserve original scale of the mesh transform
    fn_xform = om2.MFnTransform(dag)
    orig_scale = fn_xform.scale()

    t_mat = om2.MTransformationMatrix(col_np_to_mmatrix(M_local))
    t_mat.setScale(orig_scale, om2.MSpace.kTransform)
    fn_xform.setTransformation(t_mat)


def apply_cv_pose_to_camera(
    mesh_transform: str,
    camera_transform: str,
    R_cv: np.ndarray,
    t_cv: np.ndarray,
) -> None:
    """Apply OpenCV (R_cv, t_cv) pose to Maya `camera_transform` while keeping `mesh_transform` fixed.

    Since T_cv = MAYA_TO_CV_CAM @ M_cam^-1 @ M_obj_rigid, inverting gives:
        M_cam_world = M_obj_rigid @ T_cv^-1 @ MAYA_TO_CV_CAM
    """
    T_cv = np.eye(4, dtype=np.float64)
    T_cv[:3, :3] = R_cv
    T_cv[:3, 3] = t_cv.reshape(3)

    M_obj = get_world_matrix_col(mesh_transform)
    scale = get_mesh_scale(mesh_transform)
    inv_scale_mat = np.diag([1.0 / scale[0], 1.0 / scale[1], 1.0 / scale[2], 1.0])
    M_obj_rigid = M_obj @ inv_scale_mat

    M_cam_world = M_obj_rigid @ np.linalg.inv(T_cv) @ MAYA_TO_CV_CAM

    cam_dag = get_dag_path(camera_transform)
    parent_inv = mmatrix_to_col_np(cam_dag.exclusiveMatrixInverse())
    M_local = parent_inv @ M_cam_world

    fn_xform = om2.MFnTransform(cam_dag)
    orig_scale = fn_xform.scale()
    t_mat = om2.MTransformationMatrix(col_np_to_mmatrix(M_local))
    t_mat.setScale(orig_scale, om2.MSpace.kTransform)
    fn_xform.setTransformation(t_mat)


def apply_cv_pose(
    mesh_transform: str,
    camera_transform: str,
    R_cv: np.ndarray,
    t_cv: np.ndarray,
    track_mode: str = "object",
    locked_axes: Optional[dict] = None,
) -> str:
    """Apply (R_cv, t_cv) to either mesh ('object' mode) or camera ('camera' mode), respecting locked axes."""
    if locked_axes is None:
        import maya_geotracker.state as state_mod
        locked_axes = state_mod.GeoTrackerState.instance().locked_axes

    animated_node = camera_transform if track_mode == "camera" else mesh_transform
    saved_locked = {}
    if locked_axes and any(locked_axes.values()):
        for attr, is_locked in locked_axes.items():
            if is_locked:
                try:
                    saved_locked[attr] = float(cmds.getAttr(f"{animated_node}.{attr}"))
                except Exception:
                    pass

    # If TZ is locked in Object mode, rescale camera-space X/Y to keep 2D projection glued to footage
    t_apply = t_cv.copy()
    if track_mode == "object" and locked_axes and locked_axes.get("tz", False):
        _R_old, t_old = get_object_to_cv_cam(mesh_transform, camera_transform)
        z_old = float(t_old[2, 0])
        z_new = float(t_apply[2, 0])
        if z_old > 1e-4 and z_new > 1e-4:
            ratio = z_old / z_new
            t_apply[0, 0] *= ratio
            t_apply[1, 0] *= ratio
            t_apply[2, 0] = z_old

    if track_mode == "camera":
        apply_cv_pose_to_camera(mesh_transform, camera_transform, R_cv, t_apply)
    else:
        apply_cv_pose_to_mesh(mesh_transform, camera_transform, R_cv, t_apply)

    # Restore any axis explicitly locked by the user (e.g. Lock Tz to stop Z-pumping)
    for attr, orig_val in saved_locked.items():
        try:
            cmds.setAttr(f"{animated_node}.{attr}", orig_val)
        except Exception:
            pass

    return animated_node


def center_geo_to_camera(mesh_transform: str, camera_transform: str) -> bool:
    """Move `mesh_transform` directly to the center of `camera_transform`'s view (KeenTools Center Geo)."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False
    if not camera_transform or not cmds.objExists(camera_transform):
        return False

    M_cam = get_world_matrix_col(camera_transform)
    M_obj = get_world_matrix_col(mesh_transform)

    # Estimate a sensible distance: keep current depth in front of camera if reasonable, else base on bbox
    cam_pos = M_cam[:3, 3]
    cam_fwd = -M_cam[:3, 2]  # Maya camera looks down -Z
    cur_depth = float(np.dot(M_obj[:3, 3] - cam_pos, cam_fwd))

    bb = cmds.exactWorldBoundingBox(mesh_transform)
    max_dim = max(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2], 1.0)
    if 3.0 <= cur_depth <= max_dim * 25.0:
        dist = cur_depth
    else:
        dist = max(max_dim * 2.2, 20.0)

    T_offset = np.eye(4, dtype=np.float64)
    T_offset[2, 3] = -dist
    M_target_world = M_cam @ T_offset

    dag = get_dag_path(mesh_transform)
    parent_inv = mmatrix_to_col_np(dag.exclusiveMatrixInverse())
    M_local = parent_inv @ M_target_world

    fn_xform = om2.MFnTransform(dag)
    orig_scale = fn_xform.scale()
    t_mat = om2.MTransformationMatrix(col_np_to_mmatrix(M_local))
    t_mat.setScale(orig_scale, om2.MSpace.kTransform)
    fn_xform.setTransformation(t_mat)
    return True


def project_local_point_to_vp(
    local_pos: Tuple[float, float, float],
    mesh_transform: str,
    camera_transform: str,
    K: np.ndarray,
    height: int,
) -> Optional[Tuple[float, float]]:
    """Project a 3D point in mesh local space into Maya viewport bottom-left pixel coords."""
    R_cv, t_cv = get_object_to_cv_cam(mesh_transform, camera_transform)
    scale = get_mesh_scale(mesh_transform)
    p_scaled = (np.array(local_pos, dtype=np.float64) * scale).reshape(3, 1)
    p_cv = R_cv @ p_scaled + t_cv
    z = float(p_cv[2, 0])
    if z <= 1e-6:
        return None
    u = float(K[0, 0] * (p_cv[0, 0] / z) + K[0, 2])
    v = float(K[1, 1] * (p_cv[1, 0] / z) + K[1, 2])
    return cv_pixel_to_vp(u, v, height)


def raycast_mesh_from_viewport(
    mesh_transform: str,
    view: omui2.M3dView,
    vp_x: int,
    vp_y: int,
) -> Optional[Tuple[float, float, float]]:
    """Raycast from Maya viewport (vp_x, vp_y) onto `mesh_transform`.

    Returns:
        (lx, ly, lz) hit point in mesh_transform's local object space, or None if missed.
    """
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return None

    ray_origin = om2.MPoint()
    ray_dir = om2.MVector()
    view.viewToWorld(int(vp_x), int(vp_y), ray_origin, ray_dir)
    mesh_dag = get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)

    # Transform ray into mesh object space
    inv_mat = mesh_dag.inclusiveMatrixInverse()
    local_origin = om2.MFloatPoint(ray_origin * inv_mat)
    local_dir = om2.MFloatVector(ray_dir * inv_mat)
    local_dir.normalize()

    hit = fn_mesh.closestIntersection(
        local_origin,
        local_dir,
        om2.MSpace.kObject,
        1e6,
        False,  # testBothDirections
    )
    if hit is None:
        return None
    hit_point, hit_ray_param, hit_face, hit_tri, hit_bary1, hit_bary2 = hit
    if hit_face < 0 or hit_ray_param <= 0.0:
        return None
    return (float(hit_point.x), float(hit_point.y), float(hit_point.z))


def detect_image_sequence_range(file_path: str) -> Tuple[bool, int, int]:
    """Scan folder for numbered frames matching `file_path`.

    Returns:
        (is_sequence, min_frame, max_frame)
    """
    directory, filename = os.path.split(file_path)
    stem, ext = os.path.splitext(filename)
    matches = list(re.finditer(r"(\d+)", stem))
    if not matches or not os.path.isdir(directory):
        return False, 1, 1

    m = matches[-1]
    prefix = stem[:m.start()]
    suffix = stem[m.end():]
    pattern = re.compile(
        r"^" + re.escape(prefix) + r"(\d+)" + re.escape(suffix) + re.escape(ext) + r"$",
        re.IGNORECASE,
    )

    frame_nums = []
    for entry in os.listdir(directory):
        hit = pattern.match(entry)
        if hit:
            frame_nums.append(int(hit.group(1)))

    if len(frame_nums) > 1:
        return True, min(frame_nums), max(frame_nums)
    if len(frame_nums) == 1:
        return False, frame_nums[0], frame_nums[0]
    return False, 1, 1


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}

FPS_OPTIONS = [
    ("12 fps", "12fps"),
    ("15 fps (Game)", "game"),
    ("16 fps", "16fps"),
    ("23.976 fps (NTSC Film)", "23.976fps"),
    ("24 fps (Film)", "film"),
    ("25 fps (PAL)", "pal"),
    ("29.97 fps (NTSC)", "29.97fps"),
    ("29.97 fps DF", "29.97df"),
    ("30 fps", "ntsc"),
    ("47.952 fps", "47.952fps"),
    ("48 fps (HFR)", "show"),
    ("50 fps (PAL HFR)", "palf"),
    ("59.94 fps (HD/Broadcast)", "59.94fps"),
    ("60 fps", "ntscf"),
    ("90 fps", "90fps"),
    ("100 fps", "100fps"),
    ("119.88 fps", "119.88fps"),
    ("120 fps", "120fps"),
    ("240 fps", "240fps"),
]
_NAMED_FPS_MAP = {
    "game": 15.0,
    "film": 24.0,
    "pal": 25.0,
    "ntsc": 30.0,
    "show": 48.0,
    "palf": 50.0,
    "ntscf": 60.0,
    "29.97df": 29.97,
    "59.94df": 59.94,
}
_FPS_SIDECAR_NAME = ".geotracker_fps.json"
DEFAULT_FPS_UNIT = "pal"  # 25 fps fallback only when no Maya/video unit exists


def is_video_file(file_path: str) -> bool:
    return os.path.splitext(file_path)[1].lower() in VIDEO_EXTENSIONS


def fps_unit_to_float(unit_name: str) -> float:
    """Convert any Maya time unit name (named, `*fps`, or drop-frame `*df`) to float FPS."""
    u = str(unit_name or "").strip().lower()
    if u in _NAMED_FPS_MAP:
        return _NAMED_FPS_MAP[u]
    for suffix in ("fps", "df"):
        if u.endswith(suffix):
            try:
                return max(1.0, float(u[:-len(suffix)]))
            except ValueError:
                pass
    try:
        return max(1.0, float(u))
    except ValueError:
        return 24.0


def format_fps_unit_label(unit_name: str) -> str:
    """Return a clean human-readable label for any Maya time unit (including custom rates)."""
    u = str(unit_name or "").strip()
    for label, unit in FPS_OPTIONS:
        if unit == u:
            return label
    return f"{fps_unit_to_float(u):g} fps ({u})" if u else "24 fps (Film)"


def get_maya_fps_unit() -> str:
    try:
        return str(cmds.currentUnit(query=True, time=True))
    except Exception:
        return DEFAULT_FPS_UNIT


def set_maya_fps_safe(unit_name: str) -> bool:
    """Change Maya's time unit WITHOUT rescaling keyframes and snap currentTime to integer frame."""
    try:
        cmds.currentUnit(time=unit_name, updateAnimation=False)
        try:
            cur_f = int(round(cmds.currentTime(query=True)))
            cmds.currentTime(cur_f, edit=True)
        except Exception:
            pass
        return True
    except Exception:
        return False


def _find_active_image_plane_file(camera_transform: str) -> Optional[str]:
    if not camera_transform or not cmds.objExists(camera_transform):
        return None
    cam_shapes = cmds.listRelatives(camera_transform, shapes=True, type="camera", fullPath=True) or []
    if not cam_shapes:
        return None
    planes = cmds.listConnections(cam_shapes[0], type="imagePlane") or []
    for p in planes:
        ip = p if cmds.nodeType(p) == "imagePlane" else (
            (cmds.listRelatives(p, shapes=True, type="imagePlane", fullPath=True) or [None])[0]
        )
        if not ip:
            continue
        img_name = (cmds.getAttr(f"{ip}.imageName") or "").strip()
        if img_name and os.path.isfile(img_name):
            return img_name
    return None


def check_or_sync_camera_gate(camera_transform: str, apply_sync: bool = False) -> Tuple[bool, str]:
    """Check (or fix) whether `camera_transform` film aperture & render resolution match its footage.

    Returns:
        (is_synced, description)
    """
    if not camera_transform or not cmds.objExists(camera_transform):
        return True, "No camera"

    img_path = _find_active_image_plane_file(camera_transform)
    if not img_path:
        return True, "No footage"

    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return True, "Unreadable footage"

    img_h, img_w = int(img.shape[0]), int(img.shape[1])
    aspect = float(img_w) / float(max(1, img_h))

    cam_shapes = cmds.listRelatives(camera_transform, shapes=True, type="camera", fullPath=True) or []
    if not cam_shapes:
        return True, "No camera shape"
    cam = cam_shapes[0]

    h_ap = float(cmds.getAttr(f"{cam}.horizontalFilmAperture"))
    v_ap = float(cmds.getAttr(f"{cam}.verticalFilmAperture"))
    cam_aspect = h_ap / max(1e-6, v_ap)

    res_w = int(cmds.getAttr("defaultResolution.width")) if cmds.objExists("defaultResolution") else img_w
    res_h = int(cmds.getAttr("defaultResolution.height")) if cmds.objExists("defaultResolution") else img_h

    aspect_ok = abs(cam_aspect - aspect) < 0.01
    res_ok = (res_w == img_w and res_h == img_h)

    if aspect_ok and res_ok:
        return True, f"Gate OK ({img_w}x{img_h})"

    if not apply_sync:
        return False, f"Gate Mismatch! ({img_w}x{img_h})"

    cmds.setAttr(f"{cam}.filmFit", 1)  # Horizontal
    cmds.setAttr(f"{cam}.verticalFilmAperture", h_ap / aspect)
    cmds.setAttr(f"{cam}.displayResolution", 1)
    if cmds.objExists("defaultResolution"):
        cmds.setAttr("defaultResolution.width", img_w)
        cmds.setAttr("defaultResolution.height", img_h)
        cmds.setAttr("defaultResolution.deviceAspectRatio", aspect)
    return True, f"Synced Gate ({img_w}x{img_h})"


def _set_maya_fps_from_video(fps: float) -> Optional[str]:
    """Match Maya's time unit to the closest standard (or custom) video FPS."""
    if fps <= 0:
        return None
    fps_map = [
        (12.0, "12fps"),
        (15.0, "game"),
        (16.0, "16fps"),
        (23.976, "23.976fps"),
        (24.0, "film"),
        (25.0, "pal"),
        (29.97, "29.97fps"),
        (30.0, "ntsc"),
        (47.952, "47.952fps"),
        (48.0, "show"),
        (50.0, "palf"),
        (59.94, "59.94fps"),
        (60.0, "ntscf"),
        (90.0, "90fps"),
        (100.0, "100fps"),
        (119.88, "119.88fps"),
        (120.0, "120fps"),
        (240.0, "240fps"),
    ]
    closest_fps, unit_name = min(fps_map, key=lambda item: abs(item[0] - fps))
    if abs(closest_fps - fps) <= 1.2:
        if set_maya_fps_safe(unit_name):
            return unit_name
    custom_unit = f"{round(float(fps), 3):g}fps"
    if set_maya_fps_safe(custom_unit):
        return custom_unit
    return None


def _write_fps_sidecar(out_dir: str, fps: float, maya_unit: Optional[str]) -> None:
    """Save original video FPS sidecar next to extracted frames for exact reload later."""
    try:
        sidecar_path = os.path.join(out_dir, _FPS_SIDECAR_NAME)
        payload = {"fps": round(float(fps), 4), "maya_unit": str(maya_unit or "")}
        with open(sidecar_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
    except Exception:
        pass


def _read_fps_sidecar(file_path: str) -> Optional[str]:
    """Read `.geotracker_fps.json` next to an image sequence if available."""
    try:
        folder = os.path.dirname(file_path)
        sidecar_path = os.path.join(folder, _FPS_SIDECAR_NAME)
        if not os.path.isfile(sidecar_path):
            return None
        with open(sidecar_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        unit = str(data.get("maya_unit", "") or "").strip()
        return unit or None
    except Exception:
        return None


def extract_video_to_image_sequence(
    video_path: str,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    jpeg_quality: int = 95,
) -> Tuple[str, int, float]:
    """Extract a video file (.mp4/.mov/...) into a numbered JPG sequence next to the video.

    Reuses already-extracted frames if the output folder already contains them.

    Returns:
        (first_frame_path, frame_count, video_fps)
    """
    video_dir, video_name = os.path.split(video_path)
    stem, _ext = os.path.splitext(video_name)
    out_dir = os.path.join(video_dir, f"{stem}_frames")
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    first_frame_path = os.path.join(out_dir, f"{stem}_0001.jpg")
    # Reuse existing extracted sequence if frame count already matches
    if os.path.isfile(first_frame_path):
        existing_jpgs = [f for f in os.listdir(out_dir) if f.lower().endswith(".jpg")]
        if total_est > 0 and abs(len(existing_jpgs) - total_est) <= 2:
            cap.release()
            matched_unit = _set_maya_fps_from_video(fps)
            _write_fps_sidecar(out_dir, fps, matched_unit)
            return first_frame_path, len(existing_jpgs), fps

    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            idx += 1
            out_path = os.path.join(out_dir, f"{stem}_{idx:04d}.jpg")
            cv2.imwrite(out_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
            if progress_cb and (idx == 1 or idx % 5 == 0 or idx == total_est):
                progress_cb(idx, max(idx, total_est), f"Extracting video frame {idx}/{total_est or '?'}...")
    finally:
        cap.release()

    if idx == 0:
        raise RuntimeError(f"No frames could be decoded from video: {video_path}")

    matched_unit = _set_maya_fps_from_video(fps)
    _write_fps_sidecar(out_dir, fps, matched_unit)
    return first_frame_path, idx, fps


def create_camera_from_footage(
    file_path: str,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    sequence_fps_unit: Optional[str] = DEFAULT_FPS_UNIT,
) -> Tuple[str, int, int, int, int]:
    """Create a tracking camera from an image sequence OR video file, match FPS, aspect ratio & timeline.

    Returns:
        (cam_transform, min_frame, max_frame, img_w, img_h)
    """
    if is_video_file(file_path):
        file_path, _count, _fps = extract_video_to_image_sequence(file_path, progress_cb=progress_cb)
    else:
        sidecar_unit = _read_fps_sidecar(file_path)
        if sidecar_unit:
            set_maya_fps_safe(sidecar_unit)
        elif sequence_fps_unit and sequence_fps_unit != get_maya_fps_unit():
            set_maya_fps_safe(sequence_fps_unit)

    img = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
    img_h, img_w = (img.shape[0], img.shape[1]) if img is not None else (1080, 1920)
    aspect = float(img_w) / float(max(1, img_h))

    cam_xform, cam_shape = cmds.camera(name="geoTrackCam1")
    cmds.setAttr(f"{cam_shape}.focalLength", 35.0)
    cmds.setAttr(f"{cam_shape}.nearClipPlane", 0.1)
    cmds.setAttr(f"{cam_shape}.farClipPlane", 10000.0)
    cmds.setAttr(f"{cam_shape}.filmFit", 1)  # Horizontal
    h_ap = float(cmds.getAttr(f"{cam_shape}.horizontalFilmAperture"))
    cmds.setAttr(f"{cam_shape}.verticalFilmAperture", h_ap / aspect)
    cmds.setAttr(f"{cam_shape}.displayResolution", 1)
    cmds.setAttr(f"{cam_shape}.overscan", 1.1)

    # Sync Maya render resolution so film gate matches footage 1:1
    if cmds.objExists("defaultResolution"):
        cmds.setAttr("defaultResolution.width", int(img_w))
        cmds.setAttr("defaultResolution.height", int(img_h))
        cmds.setAttr("defaultResolution.deviceAspectRatio", aspect)

    _ip_xform, ip_shape = cmds.imagePlane(camera=cam_shape, fileName=file_path)
    cmds.setAttr(f"{ip_shape}.depth", 500.0)

    is_seq, min_f, max_f = detect_image_sequence_range(file_path)
    if is_seq:
        cmds.setAttr(f"{ip_shape}.useFrameExtension", 1)
        cmds.playbackOptions(
            minTime=min_f,
            maxTime=max_f,
            animationStartTime=min_f,
            animationEndTime=max_f,
        )
        cmds.currentTime(min_f, edit=True)
    else:
        min_f = int(round(cmds.playbackOptions(query=True, minTime=True)))
        max_f = int(round(cmds.playbackOptions(query=True, maxTime=True)))

    # Switch the active 3D viewport to look through the new tracking camera
    try:
        panel = cmds.getPanel(withFocus=True)
        if panel and cmds.getPanel(typeOf=panel) == "modelPanel":
            cmds.modelEditor(panel, edit=True, camera=cam_xform)
        else:
            model_panels = cmds.getPanel(type="modelPanel") or []
            if model_panels:
                cmds.modelEditor(model_panels[0], edit=True, camera=cam_xform)
    except Exception:
        try:
            cmds.lookThru(cam_xform)
        except Exception:
            pass

    return cam_xform, min_f, max_f, int(img_w), int(img_h)
