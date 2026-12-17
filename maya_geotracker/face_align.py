"""1-Click Auto-Align Face using OpenCV built-in Haar Cascade frontal & profile face detection."""

import math
import os
from typing import List, Optional, Tuple

import numpy as np
import cv2
import maya.cmds as cmds

import maya_geotracker.state as state_mod
from maya_geotracker import camera_utils, tracker


def _detect_frontal_face(
    gray_variants: List[np.ndarray], min_sz: Tuple[int, int]
) -> Optional[Tuple[int, int, int, int]]:
    """Try frontal face cascades across preprocessed grayscale variants."""
    cascades = [
        "haarcascade_frontalface_alt2.xml",
        "haarcascade_frontalface_default.xml",
        "haarcascade_frontalface_alt.xml",
    ]
    for min_nb in (4, 3):
        for c_name in cascades:
            c_path = os.path.join(cv2.data.haarcascades, c_name)
            if not os.path.isfile(c_path):
                continue
            det = cv2.CascadeClassifier(c_path)
            for g in gray_variants:
                found = det.detectMultiScale(
                    g, scaleFactor=1.08, minNeighbors=min_nb, minSize=min_sz
                )
                if len(found) > 0:
                    bx, by, bw, bh = max(found, key=lambda b: int(b[2]) * int(b[3]))
                    return int(bx), int(by), int(bw), int(bh)
    return None


def _detect_profile_face(
    gray_variants: List[np.ndarray], img_w: int, min_sz: Tuple[int, int]
) -> Optional[Tuple[int, int, int, int, str, float]]:
    """Try left and right profile face detection using haarcascade_profileface.xml."""
    p_path = os.path.join(cv2.data.haarcascades, "haarcascade_profileface.xml")
    if not os.path.isfile(p_path):
        return None
    det = cv2.CascadeClassifier(p_path)

    candidates: List[Tuple[int, int, int, int, str, float]] = []
    for g in gray_variants:
        # Left-facing profile in original image
        found_l = det.detectMultiScale(g, scaleFactor=1.08, minNeighbors=3, minSize=min_sz)
        for bx, by, bw, bh in found_l:
            candidates.append((int(bx), int(by), int(bw), int(bh), "left-profile", -65.0))

        # Right-facing profile via horizontally flipped image
        g_flip = cv2.flip(g, 1)
        found_r = det.detectMultiScale(g_flip, scaleFactor=1.08, minNeighbors=3, minSize=min_sz)
        for bx_f, by, bw, bh in found_r:
            bx = int(img_w) - (int(bx_f) + int(bw))
            candidates.append((bx, int(by), int(bw), int(bh), "right-profile", 65.0))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[2] * item[3])


def auto_align_face_at_current_frame() -> Tuple[bool, str]:
    """Detect frontal or left/right profile face in current footage frame and snap Target Mesh onto it."""
    state = state_mod.GeoTrackerState.instance()
    mesh = state.mesh_transform
    cam = state.camera_transform

    if not mesh or not cmds.objExists(mesh) or not cam or not cmds.objExists(cam):
        return False, "Select a Target Mesh (e.g. Face Mask / Head) and Camera first."

    img_plane = tracker.get_camera_image_plane(cam)
    if not img_plane:
        return False, f"No Image Plane found on camera '{cam}'."

    cur_f = state.current_frame()
    img_path = tracker.resolve_image_path_for_frame(img_plane, cur_f)
    if not img_path:
        return False, f"Cannot find image file for frame {cur_f}."

    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return False, f"Failed to read image: {img_path}"

    img_h, img_w = gray.shape[:2]
    gray_eq = cv2.equalizeHist(gray)
    gray_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray_variants = [gray_eq, gray_clahe]
    min_sz = (max(24, int(img_w * 0.06)), max(24, int(img_h * 0.06)))

    frontal_box = _detect_frontal_face(gray_variants, min_sz)
    roll_rad = 0.0
    if frontal_box is not None:
        fx, fy, fw, fh = frontal_box
        face_mode = "frontal"
        yaw_deg = 0.0

        # Estimate head roll (tilt) from left & right eye centers if both eyes are detected
        eye_xml = os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml")
        if os.path.isfile(eye_xml):
            eye_det = cv2.CascadeClassifier(eye_xml)
            roi_upper = gray_eq[int(fy):int(fy + fh * 0.55), int(fx):int(fx + fw)]
            eyes = eye_det.detectMultiScale(roi_upper, scaleFactor=1.1, minNeighbors=4, minSize=(15, 15))
            if len(eyes) >= 2:
                eyes_sorted = sorted(eyes, key=lambda e: int(e[2]) * int(e[3]), reverse=True)
                e1 = eyes_sorted[0]
                e2 = None
                for cand in eyes_sorted[1:]:
                    if abs((cand[0] + cand[2] * 0.5) - (e1[0] + e1[2] * 0.5)) > fw * 0.2:
                        e2 = cand
                        break
                if e2 is not None:
                    c1 = (e1[0] + e1[2] * 0.5, e1[1] + e1[3] * 0.5)
                    c2 = (e2[0] + e2[2] * 0.5, e2[1] + e2[3] * 0.5)
                    left_e, right_e = (c1, c2) if c1[0] < c2[0] else (c2, c1)
                    angle = math.atan2(right_e[1] - left_e[1], right_e[0] - left_e[0])
                    if abs(angle) < math.radians(35.0):
                        roll_rad = angle
    else:
        prof = _detect_profile_face(gray_variants, img_w, min_sz)
        if prof is None:
            return False, "No frontal or profile face detected in this frame. Try another frame or adjust manually."
        fx, fy, fw, fh, face_mode, yaw_deg = prof

    mesh_lower = mesh.lower()
    is_mask = "mask" in mesh_lower
    if face_mode == "frontal":
        height_factor = 1.05 if is_mask else 0.85
        face_cy = float(fy) + float(fh) * 0.52
    else:
        height_factor = 0.95 if is_mask else 0.68
        face_cy = float(fy) + float(fh) * (0.52 if is_mask else 0.64)
    face_cx = float(fx) + float(fw) * 0.5

    # Compute mesh height in scaled local space
    bb = cmds.exactWorldBoundingBox(mesh)
    mesh_h = max(bb[4] - bb[1], 1.0)

    K_img = tracker.get_image_plate_intrinsics(cam, img_w, img_h)
    dist_coeffs = camera_utils.get_dist_coeffs(state.lens_k1, state.lens_k2)

    # Solve depth Z so projected mesh height matches detected face box height
    z_depth = float(K_img[1, 1] * (mesh_h * height_factor) / max(float(fh), 10.0))
    rx_u, ry_u = camera_utils.undistort_pixel_to_ray(face_cx, face_cy, K_img, dist_coeffs)
    t_cv = np.array([[rx_u * z_depth], [ry_u * z_depth], [z_depth]], dtype=np.float64)

    # Mesh faces +Z in local space; apply local Y yaw (left/right profile), flip to camera, then roll
    yaw_rad = math.radians(yaw_deg)
    cy_y, sy_y = math.cos(yaw_rad), math.sin(yaw_rad)
    R_yaw_local = np.array([
        [cy_y, 0.0, sy_y],
        [0.0, 1.0, 0.0],
        [-sy_y, 0.0, cy_y],
    ], dtype=np.float64)
    R_face_cam = np.diag([1.0, -1.0, -1.0])
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    R_roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_cv = R_roll @ R_face_cam @ R_yaw_local

    state.push_undo()
    animated_node = camera_utils.apply_cv_pose(mesh, cam, R_cv, t_cv, track_mode=state.track_mode)
    if state.auto_keyframe:
        cmds.setKeyframe(animated_node, attribute=["tx", "ty", "tz", "rx", "ry", "rz"])

    roll_deg = math.degrees(roll_rad)
    return True, (
        f"Auto-Aligned '{mesh}' ({face_mode}, {int(fw)}x{int(fh)} px, "
        f"yaw {yaw_deg:+.0f} deg, roll {roll_deg:+.1f} deg). Refine with 3-4 Pins!"
    )
