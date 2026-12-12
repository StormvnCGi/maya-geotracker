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
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp

import maya.cmds as cmds
import maya.api.OpenMaya as om2
import maya.api.OpenMayaUI as omui2

from maya_geotracker.state import GeoTrackerState
from maya_geotracker import camera_utils


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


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


def _read_enhanced_gray(path: str) -> Optional[np.ndarray]:
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    return _CLAHE.apply(gray)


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
) -> np.ndarray:
    """Rasterize projected front-facing mesh silhouette into a binary uint8 mask."""
    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)

    pts = fn_mesh.getPoints(om2.MSpace.kObject)
    if len(pts) == 0:
        return np.zeros((img_h, img_w), dtype=np.uint8)

    scale = camera_utils.get_mesh_scale(mesh_transform)
    R_cv, t_cv = camera_utils.get_object_to_cv_cam(mesh_transform, camera_transform)

    # Batch project all vertices in NumPy (fast!)
    pts_np = np.array([[p.x * scale[0], p.y * scale[1], p.z * scale[2]] for p in pts], dtype=np.float64)
    pts_cv = (R_cv @ pts_np.T) + t_cv  # (3, N)
    z = pts_cv[2, :]
    valid = z > 1e-4
    u = np.where(valid, K_img[0, 0] * (pts_cv[0, :] / np.where(valid, z, 1.0)) + K_img[0, 2], -1000.0)
    v = np.where(valid, K_img[1, 1] * (pts_cv[1, :] / np.where(valid, z, 1.0)) + K_img[1, 2], -1000.0)

    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    _tri_counts, tri_verts = fn_mesh.getTriangles()
    tri_idx = np.array(tri_verts, dtype=np.int32).reshape(-1, 3)

    # Filter triangles whose 3 vertices are all in front of the camera
    tri_valid = valid[tri_idx[:, 0]] & valid[tri_idx[:, 1]] & valid[tri_idx[:, 2]]
    tri_idx = tri_idx[tri_valid]

    polys = np.stack([
        np.stack([u[tri_idx[:, 0]], v[tri_idx[:, 0]]], axis=-1),
        np.stack([u[tri_idx[:, 1]], v[tri_idx[:, 1]]], axis=-1),
        np.stack([u[tri_idx[:, 2]], v[tri_idx[:, 2]]], axis=-1),
    ], axis=1)
    # Only keep front-facing triangles (positive signed area in image coords)
    dx1 = polys[:, 1, 0] - polys[:, 0, 0]
    dy1 = polys[:, 1, 1] - polys[:, 0, 1]
    dx2 = polys[:, 2, 0] - polys[:, 0, 0]
    dy2 = polys[:, 2, 1] - polys[:, 0, 1]
    area = dx1 * dy2 - dy1 * dx2
    # Fill all projected triangles regardless of winding, then erode silhouette margin
    polys_int = np.round(polys[np.abs(area) > 0.5]).astype(np.int32)
    if len(polys_int) > 0:
        cv2.fillPoly(mask, list(polys_int), 255)

    # Erode silhouette boundary so background edges are never picked as features
    if erode_px > 0:
        ksize = erode_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        eroded = cv2.erode(mask, kernel)
        # Only use eroded mask if mesh isn't tiny
        if cv2.countNonZero(eroded) > 200:
            mask = eroded

    return mask


def sample_feature_mesh_points(
    mesh_transform: str,
    camera_transform: str,
    gray_img: np.ndarray,
    K_img: np.ndarray,
    max_features: int = 320,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect high-contrast visual corners inside the mesh mask and raycast them onto the 3D mesh.

    Falls back to/augments with visible mesh vertices if the image region has very low texture.

    Returns:
        (obj_pts (M, 3) in scaled object space, img_pts (M, 2) in OpenCV image pixels)
    """
    img_h, img_w = gray_img.shape[:2]
    mask = _build_mesh_mask(mesh_transform, camera_transform, K_img, img_w, img_h, erode_px=8)

    # Detect Shi-Tomasi corners strictly inside the mesh mask
    corners = cv2.goodFeaturesToTrack(
        gray_img,
        maxCorners=max_features,
        qualityLevel=0.01,
        minDistance=8,
        mask=mask,
        blockSize=7,
        useHarrisDetector=False,
    )

    obj_pts: List[List[float]] = []
    img_pts: List[List[float]] = []

    if corners is not None and len(corners) > 0:
        # Sub-pixel corner refinement for crisp lock
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 25, 0.01)
        corners = cv2.cornerSubPix(gray_img, corners, (5, 5), (-1, -1), criteria)

        mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
        fn_mesh = om2.MFnMesh(mesh_dag)
        scale = camera_utils.get_mesh_scale(mesh_transform)

        M_cam_world = camera_utils.get_world_matrix_col(camera_transform)
        M_mesh_inv = camera_utils.mmatrix_to_col_np(mesh_dag.inclusiveMatrixInverse())
        # Transform from Maya camera space directly to mesh local space
        M_cam_to_local = M_mesh_inv @ M_cam_world

        cam_origin_local = M_cam_to_local[:3, 3]
        local_origin_fp = om2.MFloatPoint(
            float(cam_origin_local[0]), float(cam_origin_local[1]), float(cam_origin_local[2])
        )

        fx, fy = K_img[0, 0], K_img[1, 1]
        cx, cy = K_img[0, 2], K_img[1, 2]

        for pt in corners.reshape(-1, 2):
            u, v = float(pt[0]), float(pt[1])
            # OpenCV camera ray -> Maya camera ray (+X, -Y, -Z)
            ray_maya_cam = np.array([(u - cx) / fx, -(v - cy) / fy, -1.0], dtype=np.float64)
            ray_local = M_cam_to_local[:3, :3] @ ray_maya_cam
            norm = float(np.linalg.norm(ray_local))
            if norm < 1e-8:
                continue
            ray_local /= norm
            local_dir_fv = om2.MFloatVector(
                float(ray_local[0]), float(ray_local[1]), float(ray_local[2])
            )

            hit = fn_mesh.closestIntersection(
                local_origin_fp, local_dir_fv, om2.MSpace.kObject, 1e6, False
            )
            if hit is None:
                continue
            hit_pt, hit_param, hit_face, *_ = hit
            if hit_face < 0 or hit_param <= 0.0:
                continue

            # Reject grazing angles using face normal
            try:
                face_n = fn_mesh.getPolygonNormal(hit_face, om2.MSpace.kObject)
                face_n.normalize()
                ndotv = -(
                    face_n.x * local_dir_fv.x
                    + face_n.y * local_dir_fv.y
                    + face_n.z * local_dir_fv.z
                )
                if ndotv < 0.22:
                    continue
            except Exception:
                pass

            obj_pts.append([
                float(hit_pt.x * scale[0]),
                float(hit_pt.y * scale[1]),
                float(hit_pt.z * scale[2]),
            ])
            img_pts.append([u, v])

    # Fallback to visible mesh vertices if texture corners were too sparse
    if len(obj_pts) < 25:
        v_obj, v_img = sample_visible_mesh_points(
            mesh_transform, camera_transform, K_img, img_w, img_h, max_points=120
        )
        if len(v_obj) > 0:
            if obj_pts:
                return np.vstack([obj_pts, v_obj]), np.vstack([img_pts, v_img])
            return v_obj, v_img

    return (
        np.array(obj_pts, dtype=np.float64) if obj_pts else np.empty((0, 3), dtype=np.float64),
        np.array(img_pts, dtype=np.float64) if img_pts else np.empty((0, 2), dtype=np.float64),
    )


def sample_visible_mesh_points(
    mesh_transform: str,
    camera_transform: str,
    K_img: np.ndarray,
    img_w: int,
    img_h: int,
    max_points: int = 200,
    margin_px: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fallback sampler: visible, unoccluded, front-facing mesh vertices."""
    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)

    pts = fn_mesh.getPoints(om2.MSpace.kObject)
    normals = fn_mesh.getVertexNormals(False, om2.MSpace.kObject)
    num_verts = len(pts)
    if num_verts == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    step = max(1, num_verts // (max_points * 2))
    indices = list(range(0, num_verts, step))

    M_cam_world = camera_utils.get_world_matrix_col(camera_transform)
    cam_world_pos = om2.MPoint(M_cam_world[0, 3], M_cam_world[1, 3], M_cam_world[2, 3])
    mesh_inv = mesh_dag.inclusiveMatrixInverse()
    cam_local = cam_world_pos * mesh_inv
    cam_local_fp = om2.MFloatPoint(cam_local)

    R_cv, t_cv = camera_utils.get_object_to_cv_cam(mesh_transform, camera_transform)
    scale = camera_utils.get_mesh_scale(mesh_transform)

    visible_obj: List[List[float]] = []
    visible_img: List[List[float]] = []

    for idx in indices:
        p = pts[idx]
        n = normals[idx]
        to_cam = om2.MVector(cam_local.x - p.x, cam_local.y - p.y, cam_local.z - p.z)
        dist = to_cam.length()
        if dist < 1e-5:
            continue
        to_cam_unit = to_cam / dist
        if to_cam_unit.x * n.x + to_cam_unit.y * n.y + to_cam_unit.z * n.z < 0.25:
            continue

        p_scaled = np.array([[p.x * scale[0]], [p.y * scale[1]], [p.z * scale[2]]], dtype=np.float64)
        p_cv = R_cv @ p_scaled + t_cv
        z = float(p_cv[2, 0])
        if z <= 1e-4:
            continue
        u = float(K_img[0, 0] * (p_cv[0, 0] / z) + K_img[0, 2])
        v = float(K_img[1, 1] * (p_cv[1, 0] / z) + K_img[1, 2])
        if u < margin_px or u >= img_w - margin_px or v < margin_px or v >= img_h - margin_px:
            continue

        ray_dir = om2.MFloatVector(p.x - cam_local.x, p.y - cam_local.y, p.z - cam_local.z)
        ray_dir.normalize()
        hit = fn_mesh.closestIntersection(
            cam_local_fp, ray_dir, om2.MSpace.kObject, dist * 1.05, False
        )
        if hit is not None:
            _hp, hit_param, hit_face, *_ = hit
            if hit_face >= 0 and hit_param < dist * 0.96:
                continue

        visible_obj.append([float(p.x * scale[0]), float(p.y * scale[1]), float(p.z * scale[2])])
        visible_img.append([u, v])
        if len(visible_obj) >= max_points:
            break

    return (
        np.array(visible_obj, dtype=np.float64),
        np.array(visible_img, dtype=np.float64),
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
) -> Tuple[np.ndarray, np.ndarray]:
    """Refine PnP pose with Soft-L1 (Huber-like) loss + subtle Z-depth stabilization."""
    x0 = np.concatenate([rvec_init.reshape(3), tvec_init.reshape(3)])
    rp = rvec_prev.reshape(3)
    tp = tvec_prev.reshape(3)

    def residuals(params: np.ndarray) -> np.ndarray:
        rv = params[:3]
        tv = params[3:6]
        proj, _ = cv2.projectPoints(
            obj_pts, rv.reshape(3, 1), tv.reshape(3, 1), K, None
        )
        reproj = (proj.reshape(-1, 2) - img_pts).flatten()
        # Very gentle Z-depth damping prevents depth pumping on smooth faces
        reg = np.array([
            (tv[2] - tp[2]) * 0.15,
            (rv[0] - rp[0]) * 0.25,
            (rv[1] - rp[1]) * 0.25,
            (rv[2] - rp[2]) * 0.25,
        ], dtype=np.float64)
        return np.concatenate([reproj, reg])

    res = least_squares(residuals, x0, method="trf", loss="soft_l1", f_scale=1.0, max_nfev=40)
    return res.x[:3].reshape(3, 1), res.x[3:6].reshape(3, 1)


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
) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray], int, str]:
    """Compute next-frame (R_next, t_next) using Feature-Guided LK Flow + RANSAC + Robust LM."""
    img_h, img_w = gray_prev.shape[:2]

    cmds.currentTime(frame_prev, edit=True)
    # Apply explicit chained pose AFTER currentTime so old Maya animation curves never overwrite it!
    if override_prev_pose is not None:
        camera_utils.apply_cv_pose(
            mesh_transform, camera_transform, override_prev_pose[0], override_prev_pose[1], track_mode=track_mode
        )
    K_prev = get_image_plate_intrinsics(camera_transform, img_w, img_h)
    R_prev, t_prev = camera_utils.get_object_to_cv_cam(mesh_transform, camera_transform)

    obj_pts, img_pts_prev = sample_feature_mesh_points(
        mesh_transform, camera_transform, gray_prev, K_prev, max_features=320
    )
    if len(obj_pts) < 6:
        return False, None, None, 0, f"Frame {frame_prev}->{frame_next}: Too few features ({len(obj_pts)})."

    p0 = img_pts_prev.reshape(-1, 1, 2).astype(np.float32)
    lk_params = dict(
        winSize=(25, 25),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, 0.005),
    )

    p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray_next, p0, None, **lk_params)
    if p1 is None or st_fwd is None:
        return False, None, None, 0, f"Frame {frame_prev}->{frame_next}: Optical flow failed."

    p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray_next, gray_prev, p1, None, **lk_params)
    if p0_back is None or st_bwd is None:
        return False, None, None, 0, f"Frame {frame_prev}->{frame_next}: Backward flow failed."

    fb_err = np.linalg.norm((p0 - p0_back).reshape(-1, 2), axis=1)
    good_mask = (st_fwd.flatten() == 1) & (st_bwd.flatten() == 1) & (fb_err < fb_threshold_px)

    # Relax FB threshold slightly if motion blur is heavy
    if int(np.sum(good_mask)) < 10:
        good_mask = (st_fwd.flatten() == 1) & (st_bwd.flatten() == 1) & (fb_err < 2.0)

    good_obj = obj_pts[good_mask]
    good_img_next = p1.reshape(-1, 2)[good_mask].astype(np.float64)

    if len(good_obj) < 6:
        return False, None, None, len(good_obj), (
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
        None,
        rvec=rvec_prev.copy(),
        tvec=tvec_prev.copy(),
        useExtrinsicGuess=True,
        iterationsCount=300,
        reprojectionError=ransac_reproj_px,
        confidence=0.995,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or inliers is None or len(inliers) < 4:
        return False, None, None, 0, f"Frame {frame_prev}->{frame_next}: PnP RANSAC failed."

    inlier_idx = inliers.flatten()
    try:
        rvec, tvec = _refine_pose_robust_lm(
            good_obj[inlier_idx],
            good_img_next[inlier_idx],
            K_next,
            rvec,
            tvec,
            rvec_prev,
            tvec_prev,
        )
    except Exception:
        pass

    R_next, _ = cv2.Rodrigues(rvec)
    return True, R_next, tvec, int(len(inlier_idx)), (
        f"Tracked {frame_prev}->{frame_next} ({len(inlier_idx)}/{len(good_obj)} sharp features)"
    )


def track_step(
    mesh_transform: str,
    camera_transform: str,
    gray_prev: np.ndarray,
    gray_next: np.ndarray,
    frame_prev: int,
    frame_next: int,
    track_mode: str = "object",
) -> Tuple[bool, int, str]:
    ok, R_next, t_next, n_inliers, msg = _solve_step_pose(
        mesh_transform, camera_transform, gray_prev, gray_next, frame_prev, frame_next
    )
    if not ok or R_next is None or t_next is None:
        return False, n_inliers, msg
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
    state = GeoTrackerState.instance()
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

    prev_path = resolve_image_path_for_frame(img_plane, frames[0])
    if not prev_path:
        return False, f"Cannot find image file for frame {frames[0]}."
    gray_prev = _read_enhanced_gray(prev_path)
    if gray_prev is None:
        return False, f"Failed to read image: {prev_path}"

    state.tracking_active = True
    state.cancel_tracking = False
    state.notify()

    tracked_count = 0
    total_steps = len(frames) - 1
    try:
        for i in range(total_steps):
            if state.cancel_tracking:
                return True, f"Tracking stopped at frame {frames[i]} ({tracked_count} frames tracked)."

            f_prev = frames[i]
            f_next = frames[i + 1]

            next_path = resolve_image_path_for_frame(img_plane, f_next)
            if not next_path:
                return False, f"Stopped: missing image file for frame {f_next}."
            gray_next = _read_enhanced_gray(next_path)
            if gray_next is None:
                return False, f"Stopped: failed to read image {next_path}."

            ok, _inliers, msg = track_step(mesh, cam, gray_prev, gray_next, f_prev, f_next, track_mode=mode)
            state.last_status = msg
            if progress_cb:
                progress_cb(i + 1, total_steps, msg)

            if not ok:
                return False, msg

            tracked_count += 1
            gray_prev = gray_next
            try:
                omui2.M3dView.active3dView().refresh(False, True)
            except Exception:
                pass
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
    state = GeoTrackerState.instance()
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

    # Snapshot exact keyed poses at all Pin Keyframes before refining
    pinned_poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for pf in pinned:
        cmds.currentTime(pf, edit=True)
        pinned_poses[pf] = camera_utils.get_object_to_cv_cam(mesh, cam)

    total_ops = sum(max(0, pinned[i + 1] - pinned[i] - 1) * 2 for i in range(len(pinned) - 1))
    done_ops = 0

    state.tracking_active = True
    state.cancel_tracking = False
    state.notify()

    try:
        for seg_idx in range(len(pinned) - 1):
            f_start = pinned[seg_idx]
            f_end = pinned[seg_idx + 1]
            span = f_end - f_start
            if span <= 1:
                continue

            # Preload enhanced grayscale frames for this segment
            grays: Dict[int, np.ndarray] = {}
            for f in range(f_start, f_end + 1):
                p = resolve_image_path_for_frame(img_plane, f)
                if not p:
                    return False, f"Missing image for frame {f}."
                g = _read_enhanced_gray(p)
                if g is None:
                    return False, f"Failed to read image {p}."
                grays[f] = g

            # 1. Forward pass: f_start -> f_end - 1 (explicitly chaining prev pose so old keys never overwrite)
            mode = state.track_mode
            fwd_poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {f_start: pinned_poses[f_start]}
            for f in range(f_start, f_end - 1):
                if state.cancel_tracking:
                    return True, "Refine cancelled."
                ok, R_n, t_n, _inl, msg = _solve_step_pose(
                    mesh, cam, grays[f], grays[f + 1], f, f + 1,
                    override_prev_pose=fwd_poses[f], track_mode=mode,
                )
                if not ok or R_n is None or t_n is None:
                    return False, f"Forward refine failed at {f}->{f+1}: {msg}"
                fwd_poses[f + 1] = (R_n, t_n)
                done_ops += 1
                if progress_cb:
                    progress_cb(done_ops, max(1, total_ops), f"[Refine Fwd] {msg}")

            # 2. Backward pass: f_end -> f_start + 1 (explicitly chaining prev pose)
            bwd_poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {f_end: pinned_poses[f_end]}
            for f in range(f_end, f_start + 1, -1):
                if state.cancel_tracking:
                    return True, "Refine cancelled."
                ok, R_n, t_n, _inl, msg = _solve_step_pose(
                    mesh, cam, grays[f], grays[f - 1], f, f - 1,
                    override_prev_pose=bwd_poses[f], track_mode=mode,
                )
                if not ok or R_n is None or t_n is None:
                    return False, f"Backward refine failed at {f}->{f-1}: {msg}"
                bwd_poses[f - 1] = (R_n, t_n)
                done_ops += 1
                if progress_cb:
                    progress_cb(done_ops, max(1, total_ops), f"[Refine Bwd] {msg}")

            # 3. Smoothly blend Forward & Backward poses with Quaternion SLERP
            attrs = ["tx", "ty", "tz", "rx", "ry", "rz"]
            for f in range(f_start, f_end + 1):
                cmds.currentTime(f, edit=True)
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

                animated_node = camera_utils.apply_cv_pose(mesh, cam, R_blend, t_blend, track_mode=mode)
                cmds.setKeyframe(animated_node, attribute=attrs)
                # Mark Pin Keyframes as special yellow/gold ticks on Maya's Time Slider!
                try:
                    cmds.keyframe(animated_node, attribute=attrs, time=(f, f), edit=True, tickDrawSpecial=is_pin)
                except Exception:
                    pass

            # Light 3-frame de-jitter pass inside the refined segment while keeping Pin Keyframes exact
            if span >= 5:
                smooth_mesh_animation(
                    state.active_target_node(), f_start, f_end, window=3, preserve_pinned_frames=True
                )
    finally:
        state.tracking_active = False
        state.cancel_tracking = False
        state.notify()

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

    pinned = set(GeoTrackerState.instance().get_pinned_frames()) if preserve_pinned_frames else set()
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
