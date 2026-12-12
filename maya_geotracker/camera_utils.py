"""Camera intrinsics, Maya <-> OpenCV coordinate conversion, and mesh raycasting utilities."""

import os
import re
from typing import Optional, Tuple
import numpy as np
import cv2

import maya.cmds as cmds
import maya.api.OpenMaya as om2
import maya.api.OpenMayaUI as omui2


# Coordinate conversion between Maya camera space (+X right, +Y up, -Z forward)
# and OpenCV camera space (+X right, +Y down, +Z forward).
# Det(S) = +1 (proper 180-deg rotation around X axis), S = S^-1 = S^T.
MAYA_TO_CV_CAM = np.diag([1.0, -1.0, -1.0, 1.0])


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


def create_camera_from_footage(file_path: str) -> Tuple[str, int, int, int, int]:
    """Create a tracking camera, attach image sequence plane, match aspect ratio & timeline, and look through it.

    Returns:
        (cam_transform, min_frame, max_frame, img_w, img_h)
    """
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
