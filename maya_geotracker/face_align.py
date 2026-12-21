"""1-Click Auto-Align Face using OpenCV YuNet 5-Landmark 6-DoF PnP (with Haar Frontal/Profile fallback)."""

import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2
import maya.cmds as cmds
import maya.api.OpenMaya as om2

import maya_geotracker.state as state_mod
from maya_geotracker import camera_utils, mesh_presets, tracker


_ICT_5_CACHE: Optional[Tuple[int, np.ndarray]] = None


def _get_ict_5_landmarks_and_count() -> Tuple[int, np.ndarray]:
    """Return (full_head_vert_count, lm5_3d) derived dynamically from ICT_IDENTITY_NPZ."""
    global _ICT_5_CACHE
    if _ICT_5_CACHE is not None:
        return _ICT_5_CACHE

    fallback_5 = np.array([
        [-2.20, 2.85, 4.40],
        [2.20, 2.85, 4.40],
        [0.00, 0.90, 7.05],
        [-1.60, -1.65, 5.20],
        [1.60, -1.65, 5.20],
    ], dtype=np.float64)
    if not os.path.isfile(mesh_presets.ICT_IDENTITY_NPZ):
        return 0, fallback_5

    try:
        with np.load(mesh_presets.ICT_IDENTITY_NPZ, allow_pickle=False) as d:
            nv = np.asarray(d["neutral_verts"], dtype=np.float64)
            lm68 = np.asarray(d["lm68_vert_ids"], dtype=np.int32)
        eye_a = np.mean(nv[lm68[36:42]], axis=0)
        eye_b = np.mean(nv[lm68[42:48]], axis=0)
        if eye_a[0] > eye_b[0]:
            eye_a, eye_b = eye_b, eye_a
        nose = nv[lm68[30]].copy()
        m_a = nv[lm68[48]].copy()
        m_b = nv[lm68[54]].copy()
        if m_a[0] > m_b[0]:
            m_a, m_b = m_b, m_a
        lm5 = np.stack([eye_a, eye_b, nose, m_a, m_b], axis=0)
        _ICT_5_CACHE = (len(nv), lm5)
        return _ICT_5_CACHE
    except Exception:
        return 0, fallback_5


def _detect_face_yunet(bgr_img: np.ndarray) -> Optional[Tuple[Tuple[int, int, int, int], np.ndarray, float]]:
    """Run OpenCV YuNet CNN face + 5-landmark detector, returning (bbox_xywh, lm_5x2, score) or None."""
    if not hasattr(cv2, "FaceDetectorYN") or not os.path.isfile(mesh_presets.YUNET_ONNX):
        return None

    img_h, img_w = bgr_img.shape[:2]
    max_side = max(img_w, img_h)
    scale = min(1.0, 960.0 / float(max(1, max_side)))
    det_w = max(64, int(round(img_w * scale)))
    det_h = max(64, int(round(img_h * scale)))

    resized = cv2.resize(bgr_img, (det_w, det_h), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr_img

    # Prepare raw BGR and CLAHE-enhanced BGR (for dark/high-contrast chiaroscuro footage)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    detector = cv2.FaceDetectorYN.create(
        mesh_presets.YUNET_ONNX, "", (det_w, det_h), score_threshold=0.52, nms_threshold=0.3, top_k=50
    )

    best = None
    inv_s = 1.0 / max(1e-6, scale)
    for variant in (resized, enhanced):
        _ok, faces = detector.detect(variant)
        if faces is None or len(faces) == 0:
            continue
        # Pick largest high-confidence face
        cand = max(faces, key=lambda r: float(r[2]) * float(r[3]) * (0.5 + float(r[14])))
        bx, by, bw, bh = float(cand[0]) * inv_s, float(cand[1]) * inv_s, float(cand[2]) * inv_s, float(cand[3]) * inv_s
        lm = np.array([
            [float(cand[4]) * inv_s, float(cand[5]) * inv_s],    # right_eye (screen-left)
            [float(cand[6]) * inv_s, float(cand[7]) * inv_s],    # left_eye (screen-right)
            [float(cand[8]) * inv_s, float(cand[9]) * inv_s],    # nose_tip
            [float(cand[10]) * inv_s, float(cand[11]) * inv_s],  # mouth_right (screen-left)
            [float(cand[12]) * inv_s, float(cand[13]) * inv_s],  # mouth_left (screen-right)
        ], dtype=np.float64)
        # Ensure screen-left < screen-right ordering for eyes and mouth corners
        if lm[0, 0] > lm[1, 0]:
            lm[[0, 1]] = lm[[1, 0]]
        if lm[3, 0] > lm[4, 0]:
            lm[[3, 4]] = lm[[4, 3]]
        score = float(cand[14])
        if best is None or (bw * bh) > (best[0][2] * best[0][3]):
            best = ((int(round(bx)), int(round(by)), int(round(bw)), int(round(bh))), lm, score)
        if best is not None:
            break
    return best


def _get_mesh_5_landmarks_3d(mesh_transform: str) -> np.ndarray:
    """Return unscaled local 3D coordinates (5, 3) matching YuNet's 5 landmarks."""
    ict_count, ict_5 = _get_ict_5_landmarks_and_count()
    ict_nose = ict_5[2]

    dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(dag)
    V = np.asarray(fn_mesh.getPoints(om2.MSpace.kObject), dtype=np.float64)[:, :3]
    if len(V) == 0:
        return ict_5.copy()

    preset_id = ""
    if cmds.attributeQuery(mesh_presets.PRESET_ID_ATTR, node=mesh_transform, exists=True):
        preset_id = str(cmds.getAttr(f"{mesh_transform}.{mesh_presets.PRESET_ID_ATTR}") or "")

    from maya_geotracker import gnm_model
    if gnm_model.is_gnm_mesh(mesh_transform):
        return gnm_model.get_gnm_5_landmarks_3d(mesh_transform=mesh_transform)

    is_ict_head = (ict_count > 0 and len(V) == ict_count) or (preset_id == "ict_vfx_head" and ict_count > 0)
    if is_ict_head:
        return ict_5.copy()

    if preset_id == "ict_vfx_face_mask":
        if cmds.attributeQuery(mesh_presets.SOURCE_VERT_MAP_ATTR, node=mesh_transform, exists=True):
            try:
                vmap = json.loads(cmds.getAttr(f"{mesh_transform}.{mesh_presets.SOURCE_VERT_MAP_ATTR}") or "[]")
                if isinstance(vmap, list) and len(vmap) == len(V) and os.path.isfile(mesh_presets.ICT_IDENTITY_NPZ):
                    with np.load(mesh_presets.ICT_IDENTITY_NPZ, allow_pickle=False) as d:
                        full_nv = np.asarray(d["neutral_verts"], dtype=np.float64)
                    sub_nv = full_nv[vmap]
                    bmin = sub_nv.min(axis=0)
                    bmax = sub_nv.max(axis=0)
                    center = 0.5 * (bmin + bmax)
                    return ict_5 - center.reshape(1, 3)
            except Exception:
                pass
        c_mask = (np.abs(V[:, 0]) < 1.0) & (V[:, 1] > -4.0) & (V[:, 1] < 6.0)
        nose = V[c_mask][int(np.argmax(V[c_mask][:, 2]))] if np.any(c_mask) else np.array([0.0, 0.0, V[:, 2].max()])
        shift = nose - ict_nose
        return ict_5 + shift.reshape(1, 3)

    # Generic custom head / face mesh estimate relative to nose tip & crown-to-nose scale S
    bmin = V.min(axis=0)
    bmax = V.max(axis=0)
    ext = np.maximum(bmax - bmin, 1e-3)
    x_mid = 0.5 * (bmin[0] + bmax[0])
    central = (
        (np.abs(V[:, 0] - x_mid) < 0.14 * ext[0])
        & (V[:, 1] > bmin[1] + 0.25 * ext[1])
        & (V[:, 1] < bmax[1] - 0.20 * ext[1])
    )
    nose = V[central][int(np.argmax(V[central][:, 2]))] if np.any(central) else np.array([x_mid, bmin[1] + 0.55 * ext[1], bmax[2]])
    nx, ny, nz = float(nose[0]), float(nose[1]), float(nose[2])
    S = max(float(bmax[1] - ny), 0.35 * float(ext[1]), 1.0)
    return np.array([
        [nx - 0.23 * S, ny + 0.27 * S, nz - 0.25 * S],
        [nx + 0.23 * S, ny + 0.27 * S, nz - 0.25 * S],
        [nx, ny, nz],
        [nx - 0.16 * S, ny - 0.25 * S, nz - 0.20 * S],
        [nx + 0.16 * S, ny - 0.25 * S, nz - 0.20 * S],
    ], dtype=np.float64)


def _solve_pnp_from_5_landmarks(
    obj_5: np.ndarray,
    img_5: np.ndarray,
    K_img: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """Solve robust 6-DoF pose from 5 facial landmarks (initialized facing the camera)."""
    iod_3d = float(np.linalg.norm(obj_5[1] - obj_5[0]))
    iod_px = float(np.linalg.norm(img_5[1] - img_5[0]))
    if iod_px < 6.0 or iod_3d < 1e-3:
        return None

    # Front-facing initial guess around eye midpoint
    R_init = np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    rv_init, _ = cv2.Rodrigues(R_init)
    z_init = float(K_img[0, 0] * iod_3d / iod_px)
    eye_mid_2d = 0.5 * (img_5[0] + img_5[1])
    eye_mid_3d = 0.5 * (obj_5[0] + obj_5[1])
    rx_u, ry_u = camera_utils.undistort_pixel_to_ray(float(eye_mid_2d[0]), float(eye_mid_2d[1]), K_img, dist_coeffs)
    p_target = np.array([[rx_u * z_init], [ry_u * z_init], [z_init]], dtype=np.float64)
    t_init = p_target - (R_init @ eye_mid_3d.reshape(3, 1))

    candidates: List[Tuple[np.ndarray, np.ndarray, float]] = []
    for method in ("iter", "sqpnp"):
        try:
            if method == "iter":
                ok, rv, tv = cv2.solvePnP(
                    obj_5, img_5, K_img, dist_coeffs,
                    rvec=rv_init.copy(), tvec=t_init.copy(),
                    useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
                )
            else:
                ok, rv, tv = cv2.solvePnP(obj_5, img_5, K_img, dist_coeffs, flags=cv2.SOLVEPNP_SQPNP)
            if not ok:
                continue
            rv, tv = cv2.solvePnPRefineLM(obj_5, img_5, K_img, dist_coeffs, rv, tv)
            R_c, _ = cv2.Rodrigues(rv)
            if float(tv[2, 0]) <= 1e-2:
                continue
            # Ensure face forward (+Z local) points toward the camera (-Z_cv)
            face_fwd_cv = R_c @ np.array([0.0, 0.0, 1.0])
            if float(face_fwd_cv[2]) >= -0.1:
                continue
            proj, _ = cv2.projectPoints(obj_5, rv, tv, K_img, dist_coeffs)
            err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_5, axis=1)))
            candidates.append((R_c, tv, err))
        except cv2.error:
            continue

    if not candidates:
        return None
    return min(candidates, key=lambda item: item[2])


def _detect_frontal_face(
    gray_variants: List[np.ndarray], min_sz: Tuple[int, int]
) -> Optional[Tuple[int, int, int, int]]:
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
    p_path = os.path.join(cv2.data.haarcascades, "haarcascade_profileface.xml")
    if not os.path.isfile(p_path):
        return None
    det = cv2.CascadeClassifier(p_path)

    candidates: List[Tuple[int, int, int, int, str, float]] = []
    for g in gray_variants:
        found_l = det.detectMultiScale(g, scaleFactor=1.08, minNeighbors=3, minSize=min_sz)
        for bx, by, bw, bh in found_l:
            candidates.append((int(bx), int(by), int(bw), int(bh), "left-profile", -65.0))

        g_flip = cv2.flip(g, 1)
        found_r = det.detectMultiScale(g_flip, scaleFactor=1.08, minNeighbors=3, minSize=min_sz)
        for bx_f, by, bw, bh in found_r:
            bx = int(img_w) - (int(bx_f) + int(bw))
            candidates.append((bx, int(by), int(bw), int(bh), "right-profile", 65.0))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[2] * item[3])


def _pick_valid_eye_pair(
    eyes: List[Tuple[int, int, int, int]], fw: float, fh: float
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    if len(eyes) < 2:
        return None

    filtered = []
    for ex, ey, ew, eh in eyes:
        if ew <= 0 or eh <= 0 or ew >= 0.36 * fw or eh >= 0.36 * fh:
            continue
        cx = float(ex) + float(ew) * 0.5
        cy = float(ey) + float(eh) * 0.5
        if 0.18 * fh <= cy <= 0.52 * fh:
            filtered.append((cx, cy, float(ew) * float(eh)))

    left_cands = [c for c in filtered if 0.10 * fw <= c[0] <= 0.46 * fw]
    right_cands = [c for c in filtered if 0.54 * fw <= c[0] <= 0.90 * fw]
    if not left_cands or not right_cands:
        return None

    best_pair = None
    best_score = -1e9
    for lx, ly, l_area in left_cands:
        for rx, ry, r_area in right_cands:
            dx = rx - lx
            dy = abs(ry - ly)
            if not (0.28 * fw <= dx <= 0.62 * fw) or dy > 0.22 * fh:
                continue
            mid_x = 0.5 * (lx + rx)
            sym_err = abs(mid_x - 0.5 * fw) / max(1.0, fw)
            tilt_err = dy / max(1.0, fh)
            size_sim = min(l_area, r_area) / max(1.0, max(l_area, r_area))
            score = size_sim - 2.5 * sym_err - 2.0 * tilt_err
            if score > best_score:
                best_score = score
                best_pair = ((lx, ly), (rx, ry))
    return best_pair


def _estimate_mesh_face_metrics(mesh_transform: str) -> Dict[str, object]:
    """Return local-space anatomical anchor points for the Haar fallback path."""
    lm5 = _get_mesh_5_landmarks_3d(mesh_transform)
    eye_mid = 0.5 * (lm5[0] + lm5[1])
    nose = lm5[2]
    mouth_mid = 0.5 * (lm5[3] + lm5[4])
    iod_3d = float(np.linalg.norm(lm5[1] - lm5[0]))
    face_center = np.array([float(nose[0]), 0.5 * (eye_mid[1] + mouth_mid[1]), float(nose[2]) - 1.8], dtype=np.float64)
    profile_center = np.array([float(nose[0]), float(eye_mid[1]) - 1.6, float(nose[2]) - 5.5], dtype=np.float64)
    return {
        "eye_mid": eye_mid,
        "face_center": face_center,
        "profile_center": profile_center,
        "iod_3d": max(1.0, iod_3d),
        "face_box_h": max(4.0, iod_3d * 2.52),
        "profile_head_h": max(5.0, iod_3d * 3.34),
    }


def auto_align_face_at_current_frame() -> Tuple[bool, str]:
    """Detect face & 5 landmarks (YuNet CNN PnP, with Haar fallback) and align Target Mesh onto it."""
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

    bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if bgr is None:
        return False, f"Failed to read image: {img_path}"

    img_h, img_w = bgr.shape[:2]
    scale = camera_utils.get_mesh_scale(mesh)
    K_img = tracker.get_image_plate_intrinsics(cam, img_w, img_h)
    dist_coeffs = camera_utils.get_dist_coeffs(state.lens_k1, state.lens_k2)

    # 1. On Google GNM Head, prefer dense GLR-729 hockey_mask outer-face PnP over 5-pt YuNet
    from maya_geotracker import gnm_model
    if gnm_model.is_gnm_mesh(mesh) and gnm_model.is_glr_available():
        glr_res = gnm_model.solve_pnp_from_glr(bgr, K_img, dist_coeffs, scale, mesh_transform=mesh)
        if glr_res is not None:
            R_cv, t_cv, med_err, bbox, _pts_img = glr_res
            state.push_undo()
            animated_node = camera_utils.apply_cv_pose(mesh, cam, R_cv, t_cv, track_mode=state.track_mode)
            if state.auto_keyframe:
                cmds.setKeyframe(animated_node, attribute=["tx", "ty", "tz", "rx", "ry", "rz"])
            return True, (
                f"Auto-Aligned '{mesh}' (Google GLR-729 hockey_mask PnP, "
                f"{bbox[2]}x{bbox[3]} px, Med Err {med_err:.1f} px)."
            )

    # 2. Primary path: OpenCV YuNet neural detector -> exact 5-landmark 6-DoF PnP
    yunet_hit = _detect_face_yunet(bgr)
    if yunet_hit is not None:
        bbox, lm_5_2d, score = yunet_hit
        obj_5 = _get_mesh_5_landmarks_3d(mesh) * scale
        pnp_res = _solve_pnp_from_5_landmarks(obj_5, lm_5_2d, K_img, dist_coeffs)
        if pnp_res is not None:
            R_cv, t_cv, mean_err = pnp_res
            state.push_undo()
            animated_node = camera_utils.apply_cv_pose(mesh, cam, R_cv, t_cv, track_mode=state.track_mode)
            if state.auto_keyframe:
                cmds.setKeyframe(animated_node, attribute=["tx", "ty", "tz", "rx", "ry", "rz"])
            return True, (
                f"Auto-Aligned '{mesh}' (YuNet 5-pt PnP, conf {score:.2f}, "
                f"{bbox[2]}x{bbox[3]} px, Err {mean_err:.1f} px). Refine with Pins!"
            )

    # 2. Fallback path: Haar Cascade frontal + eyes / left-right profile
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)
    gray_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray_variants = [gray_eq, gray_clahe]
    min_sz = (max(24, int(img_w * 0.06)), max(24, int(img_h * 0.06)))

    metrics = _estimate_mesh_face_metrics(mesh)
    frontal_box = _detect_frontal_face(gray_variants, min_sz)
    roll_rad = 0.0
    yaw_deg = 0.0

    if frontal_box is not None:
        fx, fy, fw, fh = frontal_box
        face_mode = "frontal"
        eye_pair = None
        eye_xml = os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml")
        if os.path.isfile(eye_xml):
            eye_det = cv2.CascadeClassifier(eye_xml)
            roi_upper = gray_eq[int(fy):int(fy + fh * 0.58), int(fx):int(fx + fw)]
            min_eye = max(15, int(fw * 0.05))
            eyes = eye_det.detectMultiScale(
                roi_upper, scaleFactor=1.08, minNeighbors=4, minSize=(min_eye, min_eye)
            )
            if len(eyes) >= 2:
                eye_pair = _pick_valid_eye_pair(eyes, float(fw), float(fh))

        face_box_h_s = float(metrics["face_box_h"]) * float(scale[1])
        z_box = float(K_img[1, 1] * face_box_h_s / max(float(fh), 10.0))

        if eye_pair is not None:
            (le_x, le_y), (re_x, re_y) = eye_pair
            angle = math.atan2(re_y - le_y, re_x - le_x)
            if abs(angle) < math.radians(35.0):
                roll_rad = angle

            eye_mid_x_roi = 0.5 * (le_x + re_x)
            yaw_deg = float(np.clip(((eye_mid_x_roi - 0.5 * fw) / max(1.0, 0.25 * fw)) * 28.0, -30.0, 30.0))
            iod_px = math.hypot(re_x - le_x, re_y - le_y)
            iod_3d_s = float(metrics["iod_3d"]) * float(scale[0])
            z_iod = float(K_img[0, 0] * iod_3d_s * math.cos(math.radians(yaw_deg)) / max(iod_px, 8.0))
            z_anchor = 0.55 * z_iod + 0.45 * z_box
            target_u = float(fx) + eye_mid_x_roi
            target_v = float(fy) + 0.5 * (le_y + re_y)
            p_anchor = np.asarray(metrics["eye_mid"], dtype=np.float64) * scale
            face_mode = "frontal+eyes"
        else:
            z_anchor = z_box
            target_u = float(fx) + float(fw) * 0.5
            target_v = float(fy) + float(fh) * 0.50
            p_anchor = np.asarray(metrics["face_center"], dtype=np.float64) * scale
    else:
        prof = _detect_profile_face(gray_variants, img_w, min_sz)
        if prof is None:
            return False, "No face detected in this frame. Try another frame or align manually."
        fx, fy, fw, fh, face_mode, yaw_deg = prof
        prof_h_s = float(metrics["profile_head_h"]) * float(scale[1])
        z_anchor = float(K_img[1, 1] * prof_h_s / max(float(fh), 10.0))
        target_u = float(fx) + float(fw) * 0.5
        target_v = float(fy) + float(fh) * 0.50
        p_anchor = np.asarray(metrics["profile_center"], dtype=np.float64) * scale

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

    rx_u, ry_u = camera_utils.undistort_pixel_to_ray(target_u, target_v, K_img, dist_coeffs)
    p_target_cv = np.array([[rx_u * z_anchor], [ry_u * z_anchor], [z_anchor]], dtype=np.float64)
    t_cv = p_target_cv - (R_cv @ p_anchor.reshape(3, 1))

    state.push_undo()
    animated_node = camera_utils.apply_cv_pose(mesh, cam, R_cv, t_cv, track_mode=state.track_mode)
    if state.auto_keyframe:
        cmds.setKeyframe(animated_node, attribute=["tx", "ty", "tz", "rx", "ry", "rz"])

    roll_deg = math.degrees(roll_rad)
    return True, (
        f"Auto-Aligned '{mesh}' ({face_mode}, {int(fw)}x{int(fh)} px, "
        f"yaw {yaw_deg:+.1f} deg, roll {roll_deg:+.1f} deg). Refine with 3-4 Pins!"
    )
