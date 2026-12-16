"""1-Click Auto-Align Face using OpenCV built-in Haar Cascade face & eye detection (no extra deps)."""

import math
import os
from typing import Tuple

import numpy as np
import cv2
import maya.cmds as cmds

from maya_geotracker.state import GeoTrackerState
from maya_geotracker import camera_utils, tracker


def auto_align_face_at_current_frame() -> Tuple[bool, str]:
    """Detect the main face & eye tilt in the current footage frame and snap Target Mesh onto it."""
    state = GeoTrackerState.instance()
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

    # Try alt2 first (more robust), then default frontal face cascade
    cascades = [
        os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_alt2.xml"),
        os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"),
    ]
    faces = []
    for c_path in cascades:
        if not os.path.isfile(c_path):
            continue
        det = cv2.CascadeClassifier(c_path)
        found = det.detectMultiScale(
            gray_eq, scaleFactor=1.1, minNeighbors=4, minSize=(int(img_w * 0.06), int(img_h * 0.06))
        )
        if len(found) > 0:
            faces = found
            break

    if len(faces) == 0:
        return False, "No frontal face detected in this frame. Try a clearer front-facing frame."

    # Pick largest detected face bounding box
    fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
    face_cx = float(fx) + float(fw) * 0.5
    face_cy = float(fy) + float(fh) * 0.52

    # Estimate head roll (tilt) from left & right eye centers if both eyes are detected
    roll_rad = 0.0
    eye_xml = os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml")
    if os.path.isfile(eye_xml):
        eye_det = cv2.CascadeClassifier(eye_xml)
        roi_upper = gray_eq[int(fy):int(fy + fh * 0.55), int(fx):int(fx + fw)]
        eyes = eye_det.detectMultiScale(roi_upper, scaleFactor=1.1, minNeighbors=4, minSize=(15, 15))
        if len(eyes) >= 2:
            # Sort by area descending, take 2 eyes separated horizontally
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

    # Compute mesh height in scaled local space
    bb = cmds.exactWorldBoundingBox(mesh)
    mesh_h = max(bb[4] - bb[1], 1.0)
    # Full head mesh is ~1.25x taller than the Haar inner face box; Face Mask is ~1.05x
    mesh_lower = mesh.lower()
    height_factor = 1.08 if "mask" in mesh_lower else 0.85

    K_img = tracker.get_image_plate_intrinsics(cam, img_w, img_h)
    dist_coeffs = camera_utils.get_dist_coeffs(state.lens_k1, state.lens_k2)

    # Solve depth Z so projected mesh height matches detected face box height
    z_depth = float(K_img[1, 1] * (mesh_h * height_factor) / max(float(fh), 10.0))
    rx_u, ry_u = camera_utils.undistort_pixel_to_ray(face_cx, face_cy, K_img, dist_coeffs)
    t_cv = np.array([[rx_u * z_depth], [ry_u * z_depth], [z_depth]], dtype=np.float64)

    # Mesh faces +Z in local space; in OpenCV camera space (+Z away from cam), facing camera = rotate 180 deg around X
    # Plus apply detected roll around camera Z axis
    R_face_cam = np.diag([1.0, -1.0, -1.0])
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    R_roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_cv = R_roll @ R_face_cam

    state.push_undo()
    animated_node = camera_utils.apply_cv_pose(mesh, cam, R_cv, t_cv, track_mode=state.track_mode)
    if state.auto_keyframe:
        cmds.setKeyframe(animated_node, attribute=["tx", "ty", "tz", "rx", "ry", "rz"])

    roll_deg = math.degrees(roll_rad)
    return True, f"Auto-Aligned '{mesh}' to face ({int(fw)}x{int(fh)} px, roll {roll_deg:+.1f} deg). Refine with 3-4 Pins!"
