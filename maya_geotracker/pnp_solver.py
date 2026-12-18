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
    dist_coeffs: Optional[np.ndarray] = None,
) -> np.ndarray:
    rvec = _matrix_to_rodrigues(R_cv)
    proj, _ = cv2.projectPoints(
        obj_pts.astype(np.float64),
        rvec.astype(np.float64),
        t_cv.astype(np.float64),
        K.astype(np.float64),
        dist_coeffs,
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
    dist_coeffs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve 6-DoF rigid object pose (R_cv, t_cv) for 1, 2, 3, or 4+ pins (supports radial distortion)."""
    n = len(obj_pts)
    if n == 0:
        return R_init, t_init, np.array([], dtype=np.float64)

    # 1 Pin: translate object parallel to camera image plane at the pin's current depth
    if n == 1:
        p_local = obj_pts[0].reshape(3, 1)
        p_cv_old = R_init @ p_local + t_init
        z = max(float(p_cv_old[2, 0]), 1e-3)
        u, v = img_pts[0]
        rx_u, ry_u = camera_utils.undistort_pixel_to_ray(float(u), float(v), K, dist_coeffs)
        p_cv_new = np.array([[rx_u * z], [ry_u * z], [z]], dtype=np.float64)
        t_new = t_init + (p_cv_new - p_cv_old)
        errs = _compute_reprojection_errors(obj_pts, img_pts, R_init, t_new, K, dist_coeffs)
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
                obj_pts, rv.reshape(3, 1), tv.reshape(3, 1), K, dist_coeffs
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
        errs = _compute_reprojection_errors(obj_pts, img_pts, R_new, t_new, K, dist_coeffs)
        return R_new, t_new, errs

    # 4+ Pins: try iterative PnP from current pose AND global SQPNP, pick lowest L2 RMSE
    best_R, best_t = R_init, t_init
    best_errs = _compute_reprojection_errors(obj_pts, img_pts, R_init, t_init, K, dist_coeffs)
    best_rms = float(np.sqrt(np.mean(best_errs * best_errs)))

    try:
        ok, rv, tv = cv2.solvePnP(
            obj_pts,
            img_pts,
            K,
            dist_coeffs,
            rvec=rvec_init.reshape(3, 1).copy(),
            tvec=tvec_init.reshape(3, 1).copy(),
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok and float(tv[2, 0]) > 1e-4:
            R_c = _rodrigues_to_matrix(rv)
            errs_c = _compute_reprojection_errors(obj_pts, img_pts, R_c, tv, K, dist_coeffs)
            rms_c = float(np.sqrt(np.mean(errs_c * errs_c)))
            if rms_c + 1e-6 < best_rms:
                best_R, best_t, best_errs, best_rms = R_c, tv, errs_c, rms_c
    except cv2.error:
        pass

    if best_rms > 2.0:
        try:
            ok, rv, tv = cv2.solvePnP(
                obj_pts, img_pts, K, dist_coeffs, flags=cv2.SOLVEPNP_SQPNP
            )
            if ok and float(tv[2, 0]) > 1e-4:
                rv, tv = cv2.solvePnPRefineLM(obj_pts, img_pts, K, dist_coeffs, rv, tv)
                if float(tv[2, 0]) > 1e-4:
                    R_c = _rodrigues_to_matrix(rv)
                    errs_c = _compute_reprojection_errors(obj_pts, img_pts, R_c, tv, K, dist_coeffs)
                    rms_c = float(np.sqrt(np.mean(errs_c * errs_c)))
                    if rms_c + 1e-6 < best_rms:
                        best_R, best_t, best_errs, best_rms = R_c, tv, errs_c, rms_c
        except cv2.error:
            pass

    return best_R, best_t, best_errs


def solve_pose_and_focal(
    obj_pts: np.ndarray,
    img_pts: np.ndarray,
    K_init: np.ndarray,
    R_init: np.ndarray,
    t_init: np.ndarray,
    dist_coeffs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Jointly optimize 6-DoF pose AND focal length scale factor (requires >= 6 pins)."""
    R_pnp, t_pnp, errs_pnp = solve_pose_from_pins(obj_pts, img_pts, K_init, R_init, t_init, dist_coeffs)
    if len(obj_pts) < 6:
        return R_pnp, t_pnp, 1.0, errs_pnp

    rv0 = _matrix_to_rodrigues(R_pnp)
    tv0 = t_pnp.reshape(3)
    x0 = np.concatenate([rv0, tv0, [1.0]])

    def residuals(params: np.ndarray) -> np.ndarray:
        rv = params[:3]
        tv = params[3:6]
        f_scale = float(np.clip(params[6], 0.85, 1.15))
        K_test = K_init.copy()
        K_test[0, 0] *= f_scale
        K_test[1, 1] *= f_scale
        proj, _ = cv2.projectPoints(
            obj_pts, rv.reshape(3, 1), tv.reshape(3, 1), K_test, dist_coeffs
        )
        reproj = (proj.reshape(-1, 2) - img_pts).flatten()
        prior = np.array([(f_scale - 1.0) * 3.0], dtype=np.float64)
        return np.concatenate([reproj, prior])

    res = least_squares(residuals, x0, method="lm", max_nfev=80)
    f_scale = float(np.clip(res.x[6], 0.85, 1.15))
    K_new = K_init.copy()
    K_new[0, 0] *= f_scale
    K_new[1, 1] *= f_scale
    R_new = _rodrigues_to_matrix(res.x[:3])
    t_new = res.x[3:6].reshape(3, 1)
    errs = _compute_reprojection_errors(obj_pts, img_pts, R_new, t_new, K_new, dist_coeffs)
    if float(np.mean(errs)) + 0.25 >= float(np.mean(errs_pnp)):
        return R_pnp, t_pnp, 1.0, errs_pnp
    return R_new, t_new, f_scale, errs


def estimate_lens_distortion_from_current_pins() -> Tuple[bool, float, float, str]:
    """Estimate radial lens distortion (k1, k2) + pose jointly from >= 6 pins on current frame."""
    state = state_mod.GeoTrackerState.instance()
    cur_f = state.current_frame()
    targets = state.targets_by_frame.get(cur_f, {})
    active_pins = [p for p in state.pins if p.pin_id in targets]
    if not state.mesh_transform or not state.camera_transform or len(active_pins) < 6:
        return False, state.lens_k1, state.lens_k2, "Need at least 6 pins on current frame to estimate k1/k2."

    view = camera_utils.get_view_for_camera(state.camera_transform)
    K, _w, _h = camera_utils.get_viewport_intrinsics(view)
    scale = camera_utils.get_mesh_scale(state.mesh_transform)
    obj_pts = np.array([p.local_pos for p in active_pins], dtype=np.float64) * scale
    img_pts = np.array(
        [camera_utils.ray_to_cv_pixel(*targets[p.pin_id], K) for p in active_pins],
        dtype=np.float64,
    )
    R_init, t_init = camera_utils.get_object_to_cv_cam(state.mesh_transform, state.camera_transform)
    rv0 = _matrix_to_rodrigues(R_init)
    tv0 = t_init.reshape(3)
    x0 = np.concatenate([rv0, tv0, [state.lens_k1, state.lens_k2]])

    def residuals(params: np.ndarray) -> np.ndarray:
        rv = params[:3]
        tv = params[3:6]
        k1 = float(np.clip(params[6], -0.6, 0.6))
        k2 = float(np.clip(params[7], -0.4, 0.4))
        dc = np.array([k1, k2, 0.0, 0.0], dtype=np.float64)
        proj, _ = cv2.projectPoints(obj_pts, rv.reshape(3, 1), tv.reshape(3, 1), K, dc)
        reproj = (proj.reshape(-1, 2) - img_pts).flatten()
        # Mild regularization keeps distortion physically plausible
        reg = np.array([k1 * 1.5, k2 * 3.0], dtype=np.float64)
        return np.concatenate([reproj, reg])

    res = least_squares(residuals, x0, method="lm", max_nfev=100)
    k1_new = float(np.clip(res.x[6], -0.6, 0.6))
    k2_new = float(np.clip(res.x[7], -0.4, 0.4))
    state.lens_k1 = round(k1_new, 4)
    state.lens_k2 = round(k2_new, 4)
    state.save_to_scene()
    solve_current_state(keyframe=state.auto_keyframe)
    return True, state.lens_k1, state.lens_k2, f"Estimated Lens Distortion: k1={state.lens_k1:.4f}, k2={state.lens_k2:.4f}"


def solve_current_state(keyframe: bool = False) -> Tuple[bool, float]:
    """Solve pose (and optionally focal length) for the current frame's pinned targets."""
    state = state_mod.GeoTrackerState.instance()
    cur_f = state.current_frame()
    targets = state.targets_by_frame.get(cur_f, {})
    active_pins = [p for p in state.pins if p.pin_id in targets]

    if not state.mesh_transform or not state.camera_transform or not active_pins:
        return False, 0.0

    if state.live_reshape_face and len(active_pins) >= 4:
        from maya_geotracker import face_reshape
        if face_reshape.is_reshapable_mesh(state.mesh_transform):
            ok, mean_err, _msg = face_reshape.solve_reshape_from_pins(
                multi_frame=False,
                keyframe=keyframe or state.auto_keyframe,
                fit_expressions=state.reshape_fit_expressions,
                lock_symmetry=state.reshape_lock_symmetry,
                estimate_focal=state.reshape_estimate_focal,
                fast_interactive=True,
            )
            return ok, mean_err

    view = camera_utils.get_view_for_camera(state.camera_transform)
    K, _w, _h = camera_utils.get_viewport_intrinsics(view)

    scale = camera_utils.get_mesh_scale(state.mesh_transform)
    obj_pts = np.array([p.local_pos for p in active_pins], dtype=np.float64) * scale
    img_pts = np.array(
        [camera_utils.ray_to_cv_pixel(*targets[p.pin_id], K) for p in active_pins],
        dtype=np.float64,
    )

    R_init, t_init = camera_utils.get_object_to_cv_cam(state.mesh_transform, state.camera_transform)
    dist_coeffs = camera_utils.get_dist_coeffs(state.lens_k1, state.lens_k2)

    focal_note = ""
    if state.estimate_focal and len(active_pins) >= 6:
        R_new, t_new, f_scale, errs = solve_pose_and_focal(obj_pts, img_pts, K, R_init, t_init, dist_coeffs)
        cam_shapes = cmds.listRelatives(state.camera_transform, shapes=True, type="camera") or []
        if cam_shapes and abs(f_scale - 1.0) > 1e-4:
            old_fl = float(cmds.getAttr(f"{cam_shapes[0]}.focalLength"))
            new_fl = float(np.clip(old_fl * f_scale, 18.0, 200.0))
            actual_scale = new_fl / max(1e-4, old_fl)
            cmds.setAttr(f"{cam_shapes[0]}.focalLength", new_fl)
            for _f, tmap in state.targets_by_frame.items():
                for pid, (rx, ry) in list(tmap.items()):
                    tmap[pid] = (float(rx) / actual_scale, float(ry) / actual_scale)
            focal_note = f" | FL: {new_fl:.1f}mm"
    else:
        R_new, t_new, errs = solve_pose_from_pins(obj_pts, img_pts, K, R_init, t_init, dist_coeffs)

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
