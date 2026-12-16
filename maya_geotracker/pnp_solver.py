"""PnP, Levenberg-Marquardt 6-DoF Pose, and Optional Focal Length Solver for Maya GeoTracker."""

from typing import Optional, Tuple
import numpy as np
import cv2
from scipy.optimize import least_squares
import maya.cmds as cmds

import maya_geotracker.state as state_mod
from maya_geotracker import camera_utils


def _rodrigues_to_matrix(rvec: np.ndarray) -> np.ndarray:
    R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    return R


def _matrix_to_rodrigues(R: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(R)
    return rvec.reshape(3)


def _compute_reprojection_errors(
    obj_pts: np.ndarray,
    img_pts: np.ndarray,
    R_cv: np.ndarray,
    t_cv: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    rvec = _matrix_to_rodrigues(R_cv)
    proj, _ = cv2.projectPoints(
        obj_pts.astype(np.float64),
        rvec.astype(np.float64),
        t_cv.astype(np.float64),
        K.astype(np.float64),
        None,
    )
    proj = proj.reshape(-1, 2)
    diffs = proj - img_pts
    return np.linalg.norm(diffs, axis=1)


def solve_pose_from_pins(
    obj_pts: np.ndarray,
    img_pts: np.ndarray,
    K: np.ndarray,
    R_init: np.ndarray,
    t_init: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve 6-DoF rigid object pose (R_cv, t_cv) for 1, 2, 3, or 4+ pins."""
    n = len(obj_pts)
    if n == 0:
        return R_init, t_init, np.array([], dtype=np.float64)

    # 1 Pin: translate object parallel to camera image plane at the pin's current depth
    if n == 1:
        p_local = obj_pts[0].reshape(3, 1)
        p_cv_old = R_init @ p_local + t_init
        z = max(float(p_cv_old[2, 0]), 1e-3)
        u, v = img_pts[0]
        target_x = (u - K[0, 2]) / K[0, 0] * z
        target_y = (v - K[1, 2]) / K[1, 1] * z
        p_cv_new = np.array([[target_x], [target_y], [z]], dtype=np.float64)
        t_new = t_init + (p_cv_new - p_cv_old)
        errs = _compute_reprojection_errors(obj_pts, img_pts, R_init, t_new, K)
        return R_init, t_new, errs

    rvec_init = _matrix_to_rodrigues(R_init)
    tvec_init = t_init.reshape(3)

    # 2 or 3 Pins: damped Levenberg-Marquardt initialized from current pose
    if n in (2, 3):
        x0 = np.concatenate([rvec_init, tvec_init])
        reg_rot = 0.25 if n == 2 else 0.05
        reg_tz = 0.05 if n == 2 else 0.01

        def residuals(params: np.ndarray) -> np.ndarray:
            rv = params[:3]
            tv = params[3:6]
            proj, _ = cv2.projectPoints(
                obj_pts, rv.reshape(3, 1), tv.reshape(3, 1), K, None
            )
            reproj = (proj.reshape(-1, 2) - img_pts).flatten()
            reg = np.array([
                (rv[0] - rvec_init[0]) * reg_rot,
                (rv[1] - rvec_init[1]) * reg_rot,
                (rv[2] - rvec_init[2]) * reg_rot,
                (tv[2] - tvec_init[2]) * reg_tz,
            ], dtype=np.float64)
            return np.concatenate([reproj, reg])

        res = least_squares(residuals, x0, method="lm", max_nfev=60)
        R_new = _rodrigues_to_matrix(res.x[:3])
        t_new = res.x[3:6].reshape(3, 1)
        errs = _compute_reprojection_errors(obj_pts, img_pts, R_new, t_new, K)
        return R_new, t_new, errs

    # 4+ Pins: try iterative PnP from current pose AND global SQPNP, pick lowest error
    best_R, best_t = R_init, t_init
    best_errs = _compute_reprojection_errors(obj_pts, img_pts, R_init, t_init, K)
    best_mean = float(np.mean(best_errs))

    try:
        ok, rv, tv = cv2.solvePnP(
            obj_pts,
            img_pts,
            K,
            None,
            rvec=rvec_init.reshape(3, 1).copy(),
            tvec=tvec_init.reshape(3, 1).copy(),
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok and float(tv[2, 0]) > 1e-4:
            R_c = _rodrigues_to_matrix(rv)
            errs_c = _compute_reprojection_errors(obj_pts, img_pts, R_c, tv, K)
            mean_c = float(np.mean(errs_c))
            if mean_c < best_mean:
                best_R, best_t, best_errs, best_mean = R_c, tv, errs_c, mean_c
    except cv2.error:
        pass

    if best_mean > 2.0:
        try:
            ok, rv, tv = cv2.solvePnP(
                obj_pts, img_pts, K, None, flags=cv2.SOLVEPNP_SQPNP
            )
            if ok and float(tv[2, 0]) > 1e-4:
                rv, tv = cv2.solvePnPRefineLM(obj_pts, img_pts, K, None, rv, tv)
                if float(tv[2, 0]) > 1e-4:
                    R_c = _rodrigues_to_matrix(rv)
                    errs_c = _compute_reprojection_errors(obj_pts, img_pts, R_c, tv, K)
                    mean_c = float(np.mean(errs_c))
                    if mean_c < best_mean:
                        best_R, best_t, best_errs, best_mean = R_c, tv, errs_c, mean_c
        except cv2.error:
            pass

    return best_R, best_t, best_errs


def solve_pose_and_focal(
    obj_pts: np.ndarray,
    img_pts: np.ndarray,
    K_init: np.ndarray,
    R_init: np.ndarray,
    t_init: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Jointly optimize 6-DoF pose AND focal length scale factor (requires >= 4 pins).

    Returns:
        (R_new, t_new, focal_scale, errors_px)
    """
    R_pnp, t_pnp, errs_pnp = solve_pose_from_pins(obj_pts, img_pts, K_init, R_init, t_init)
    if len(obj_pts) < 4:
        return R_pnp, t_pnp, 1.0, errs_pnp

    rv0 = _matrix_to_rodrigues(R_pnp)
    tv0 = t_pnp.reshape(3)
    x0 = np.concatenate([rv0, tv0, [1.0]])  # params[6] = focal scale factor

    def residuals(params: np.ndarray) -> np.ndarray:
        rv = params[:3]
        tv = params[3:6]
        f_scale = float(np.clip(params[6], 0.2, 5.0))
        K_test = K_init.copy()
        K_test[0, 0] *= f_scale
        K_test[1, 1] *= f_scale
        proj, _ = cv2.projectPoints(
            obj_pts, rv.reshape(3, 1), tv.reshape(3, 1), K_test, None
        )
        reproj = (proj.reshape(-1, 2) - img_pts).flatten()
        # Mild prior on focal scale to avoid degenerate zoom-depth trade-off
        prior = np.array([(f_scale - 1.0) * 0.5], dtype=np.float64)
        return np.concatenate([reproj, prior])

    res = least_squares(residuals, x0, method="lm", max_nfev=80)
    f_scale = float(np.clip(res.x[6], 0.2, 5.0))
    K_new = K_init.copy()
    K_new[0, 0] *= f_scale
    K_new[1, 1] *= f_scale
    R_new = _rodrigues_to_matrix(res.x[:3])
    t_new = res.x[3:6].reshape(3, 1)
    errs = _compute_reprojection_errors(obj_pts, img_pts, R_new, t_new, K_new)
    return R_new, t_new, f_scale, errs


def solve_current_state(keyframe: bool = False) -> Tuple[bool, float]:
    """Solve pose (and optionally focal length) for the current frame's pinned targets."""
    state = state_mod.GeoTrackerState.instance()
    cur_f = state.current_frame()
    targets = state.targets_by_frame.get(cur_f, {})
    active_pins = [p for p in state.pins if p.pin_id in targets]

    if not state.mesh_transform or not state.camera_transform or not active_pins:
        return False, 0.0

    view = camera_utils.get_view_for_camera(state.camera_transform)
    K, _w, _h = camera_utils.get_viewport_intrinsics(view)

    scale = camera_utils.get_mesh_scale(state.mesh_transform)
    obj_pts = np.array([p.local_pos for p in active_pins], dtype=np.float64) * scale
    img_pts = np.array(
        [camera_utils.ray_to_cv_pixel(*targets[p.pin_id], K) for p in active_pins],
        dtype=np.float64,
    )

    R_init, t_init = camera_utils.get_object_to_cv_cam(state.mesh_transform, state.camera_transform)

    focal_note = ""
    if state.estimate_focal and len(active_pins) >= 4:
        R_new, t_new, f_scale, errs = solve_pose_and_focal(obj_pts, img_pts, K, R_init, t_init)
        cam_shapes = cmds.listRelatives(state.camera_transform, shapes=True, type="camera") or []
        if cam_shapes and abs(f_scale - 1.0) > 1e-4:
            old_fl = cmds.getAttr(f"{cam_shapes[0]}.focalLength")
            new_fl = float(np.clip(old_fl * f_scale, 8.0, 400.0))
            cmds.setAttr(f"{cam_shapes[0]}.focalLength", new_fl)
            for p in active_pins:
                rx, ry = targets[p.pin_id]
                targets[p.pin_id] = (rx / f_scale, ry / f_scale)
            focal_note = f" | FL: {new_fl:.1f}mm"
    else:
        R_new, t_new, errs = solve_pose_from_pins(obj_pts, img_pts, K, R_init, t_init)

    animated_node = camera_utils.apply_cv_pose(
        state.mesh_transform, state.camera_transform, R_new, t_new, track_mode=state.track_mode
    )

    if keyframe or state.auto_keyframe:
        attrs = ["tx", "ty", "tz", "rx", "ry", "rz"]
        cmds.setKeyframe(animated_node, attribute=attrs)
        # Highlight Pin Keyframe with special yellow/gold tick on Maya's Time Slider
        try:
            cmds.keyframe(animated_node, attribute=attrs, time=(cur_f, cur_f), edit=True, tickDrawSpecial=True)
        except Exception:
            pass

    for pin, err in zip(active_pins, errs):
        pin.error_px = float(err)

    mean_err = float(np.mean(errs)) if len(errs) else 0.0
    state.last_mean_error = mean_err
    mode_tag = "CAM" if state.track_mode == "camera" else "OBJ"
    state.last_status = f"Frame {cur_f} [{mode_tag}]: Solved {len(active_pins)} pin(s) | Err: {mean_err:.2f} px{focal_note}"
    state.notify()
    return True, mean_err
