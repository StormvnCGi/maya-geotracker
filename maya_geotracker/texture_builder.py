"""KeenTools-style Texture Builder: multi-frame footage projection onto mesh UVs + Redshift material."""

import os
from typing import Callable, List, Optional, Tuple

import numpy as np
import cv2

import maya.cmds as cmds
import maya.api.OpenMaya as om2

import maya_geotracker.state as state_mod
from maya_geotracker import camera_utils, tracker


def _rasterize_mesh_uv_buffers(
    mesh_transform: str, tex_size: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize mesh triangles into UV space to build per-texel (local_pos, local_normal, valid_mask).

    Returns:
        pos_buf: (H, W, 3) float32 scaled local 3D positions
        norm_buf: (H, W, 3) float32 unit local surface normals
        valid_mask: (H, W) bool indicating texels inside UV islands
    """
    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)

    pts = fn_mesh.getPoints(om2.MSpace.kObject)
    normals = fn_mesh.getVertexNormals(False, om2.MSpace.kObject)
    u_arr, v_arr = fn_mesh.getUVs()
    if len(u_arr) == 0:
        raise RuntimeError(f"Mesh '{mesh_transform}' has no UVs. Create UVs before baking texture.")

    scale = camera_utils.get_mesh_scale(mesh_transform).astype(np.float32)
    pts_np = np.asarray(pts, dtype=np.float32)[:, :3] * scale
    nrm_np = np.asarray(normals, dtype=np.float32)[:, :3]
    n_len = np.linalg.norm(nrm_np, axis=1, keepdims=True)
    nrm_np = np.divide(nrm_np, np.where(n_len > 1e-6, n_len, 1.0))

    pos_buf = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    norm_buf = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    valid_mask = np.zeros((tex_size, tex_size), dtype=bool)

    it_poly = om2.MItMeshPolygon(mesh_dag)
    while not it_poly.isDone():
        if it_poly.hasUVs():
            poly_verts = list(it_poly.getVertices())
            poly_uv_ids = [it_poly.getUVIndex(i) for i in range(len(poly_verts))]
            # Fan-triangulate polygon (handles quads & tris cleanly)
            for k in range(1, len(poly_verts) - 1):
                vi = (poly_verts[0], poly_verts[k], poly_verts[k + 1])
                ui = (poly_uv_ids[0], poly_uv_ids[k], poly_uv_ids[k + 1])

                # Map UV [0..1] to pixel coords (top-left origin: v_px = (1 - v) * (H - 1))
                x0, y0 = u_arr[ui[0]] * (tex_size - 1), (1.0 - v_arr[ui[0]]) * (tex_size - 1)
                x1, y1 = u_arr[ui[1]] * (tex_size - 1), (1.0 - v_arr[ui[1]]) * (tex_size - 1)
                x2, y2 = u_arr[ui[2]] * (tex_size - 1), (1.0 - v_arr[ui[2]]) * (tex_size - 1)

                min_x = max(0, int(np.floor(min(x0, x1, x2))))
                max_x = min(tex_size - 1, int(np.ceil(max(x0, x1, x2))))
                min_y = max(0, int(np.floor(min(y0, y1, y2))))
                max_y = min(tex_size - 1, int(np.ceil(max(y0, y1, y2))))
                if max_x < min_x or max_y < min_y:
                    continue

                denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
                if abs(denom) < 1e-8:
                    continue
                inv_denom = 1.0 / denom

                xs = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5
                ys = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.5
                gx, gy = np.meshgrid(xs, ys)

                w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) * inv_denom
                w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) * inv_denom
                w2 = 1.0 - w0 - w1

                inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
                if not np.any(inside):
                    continue

                iy, ix = np.where(inside)
                py = iy + min_y
                px = ix + min_x
                b0 = w0[inside][:, None]
                b1 = w1[inside][:, None]
                b2 = w2[inside][:, None]

                pos_buf[py, px] = b0 * pts_np[vi[0]] + b1 * pts_np[vi[1]] + b2 * pts_np[vi[2]]
                n_interp = b0 * nrm_np[vi[0]] + b1 * nrm_np[vi[1]] + b2 * nrm_np[vi[2]]
                n_norm = np.linalg.norm(n_interp, axis=1, keepdims=True)
                norm_buf[py, px] = np.divide(n_interp, np.where(n_norm > 1e-6, n_norm, 1.0))
                valid_mask[py, px] = True
        it_poly.next()

    return pos_buf, norm_buf, valid_mask


def _pad_uv_seams(tex_bgr: np.ndarray, filled_mask: np.ndarray, iterations: int = 8) -> np.ndarray:
    """Dilate valid texel colors outward into empty UV margin pixels to prevent dark seam lines."""
    out = tex_bgr.copy()
    mask = filled_mask.astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    for _ in range(iterations):
        dilated_mask = cv2.dilate(mask, kernel)
        border = (dilated_mask > 0) & (mask == 0)
        if not np.any(border):
            break
        # Average valid neighbor colors via normalized box filter
        valid_f = mask.astype(np.float32)[:, :, None]
        sum_col = cv2.blur(out.astype(np.float32) * valid_f, (3, 3))
        sum_w = cv2.blur(mask.astype(np.float32), (3, 3))[:, :, None]
        avg_col = np.divide(sum_col, np.where(sum_w > 1e-5, sum_w, 1.0))
        out[border] = np.clip(avg_col[border], 0, 255).astype(np.uint8)
        mask = dilated_mask
    return out


def bake_texture_from_frames(
    output_path: str,
    frames: List[int],
    tex_size: int = 2048,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[bool, str]:
    """Project & blend color footage from `frames` onto Target Mesh UVs and save as PNG/JPG."""
    state = state_mod.GeoTrackerState.instance()
    mesh = state.mesh_transform
    cam = state.camera_transform

    if not mesh or not cmds.objExists(mesh) or not cam or not cmds.objExists(cam):
        return False, "Select a valid Target Mesh and Camera first."
    if not frames:
        return False, "No frames selected for baking."

    img_plane = tracker.get_camera_image_plane(cam)
    if not img_plane:
        return False, f"No Image Plane found on camera '{cam}'."

    if progress_cb:
        progress_cb(0, len(frames) + 2, f"Rasterizing {tex_size}x{tex_size} UV map...")

    try:
        pos_buf, norm_buf, valid_mask = _rasterize_mesh_uv_buffers(mesh, int(tex_size))
    except Exception as exc:
        return False, str(exc)

    if not np.any(valid_mask):
        return False, f"Mesh '{mesh}' produced an empty UV map."

    vy, vx = np.where(valid_mask)
    pts_local = pos_buf[vy, vx].astype(np.float64)    # (M, 3)
    nrm_local = norm_buf[vy, vx].astype(np.float64)   # (M, 3)
    num_texels = len(vy)

    accum_bgr = np.zeros((num_texels, 3), dtype=np.float64)
    accum_w = np.zeros((num_texels, 1), dtype=np.float64)

    dist_coeffs = camera_utils.get_dist_coeffs(state.lens_k1, state.lens_k2)
    orig_time = cmds.currentTime(query=True)

    try:
        for idx, f in enumerate(frames):
            if progress_cb:
                progress_cb(idx + 1, len(frames) + 2, f"Projecting frame {f} ({idx + 1}/{len(frames)})...")

            img_path = tracker.resolve_image_path_for_frame(img_plane, f)
            if not img_path:
                continue
            img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue
            img_h, img_w = img_bgr.shape[:2]

            cmds.currentTime(f, edit=True)
            K_img = tracker.get_image_plate_intrinsics(cam, img_w, img_h)
            R_cv, t_cv = camera_utils.get_object_to_cv_cam(mesh, cam)

            # Transform texel 3D points & normals to OpenCV camera space
            pts_cv = (pts_local @ R_cv.T) + t_cv.reshape(1, 3)
            nrm_cv = nrm_local @ R_cv.T

            # View direction from surface point to camera origin (0,0,0)
            to_cam = -pts_cv
            dists = np.linalg.norm(to_cam, axis=1, keepdims=True)
            to_cam_unit = np.divide(to_cam, np.where(dists > 1e-6, dists, 1.0))
            ndotv = np.sum(nrm_cv * to_cam_unit, axis=1)

            front_ok = (pts_cv[:, 2] > 1e-4) & (ndotv > 0.15)
            if not np.any(front_ok):
                continue

            # Fast vectorized pinhole + radial distortion projection (avoids huge cv2.projectPoints Jacobian)
            pts_f = pts_cv[front_ok]
            x_n = pts_f[:, 0] / pts_f[:, 2]
            y_n = pts_f[:, 1] / pts_f[:, 2]
            if dist_coeffs is not None:
                k1, k2 = float(dist_coeffs[0]), float(dist_coeffs[1])
                r2 = x_n * x_n + y_n * y_n
                rad = 1.0 + k1 * r2 + k2 * r2 * r2
                x_n = x_n * rad
                y_n = y_n * rad

            u_p = K_img[0, 0] * x_n + K_img[0, 2]
            v_p = K_img[1, 1] * y_n + K_img[1, 2]
            in_bounds = (u_p >= 1.0) & (u_p < img_w - 2.0) & (v_p >= 1.0) & (v_p < img_h - 2.0)
            if not np.any(in_bounds):
                continue

            # v0.8: Automatically reject pixels occluded by the 2D Occlusion Mask (clean-plate baking!)
            if state.mask_2d_path:
                occ_2d = tracker.load_2d_occlusion_mask(
                    state.mask_2d_path,
                    f,
                    img_w,
                    img_h,
                    invert=state.mask_2d_invert,
                    strict_sequence=state.mask_2d_sequence_mode,
                )
                if occ_2d is not None:
                    u_i = np.clip(np.round(u_p).astype(np.int32), 0, img_w - 1)
                    v_i = np.clip(np.round(v_p).astype(np.int32), 0, img_h - 1)
                    in_bounds = in_bounds & (occ_2d[v_i, u_i] == 0)
                    if not np.any(in_bounds):
                        continue

            front_indices = np.where(front_ok)[0][in_bounds]
            # Use 2D (tex_size, tex_size) maps for cv2.remap so dimension never exceeds OpenCV's 32767 SHRT_MAX limit!
            map_x = np.full((tex_size, tex_size), -1.0, dtype=np.float32)
            map_y = np.full((tex_size, tex_size), -1.0, dtype=np.float32)
            sy = vy[front_indices]
            sx = vx[front_indices]
            map_x[sy, sx] = u_p[in_bounds].astype(np.float32)
            map_y[sy, sx] = v_p[in_bounds].astype(np.float32)

            remapped = cv2.remap(
                img_bgr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
            )
            sampled = remapped[sy, sx]

            # Weight by facing angle squared so straight-on frames dominate grazing frames
            w = (ndotv[front_indices] ** 2).reshape(-1, 1)
            accum_bgr[front_indices] += sampled.astype(np.float64) * w
            accum_w[front_indices] += w
    finally:
        cmds.currentTime(orig_time, edit=True)

    if progress_cb:
        progress_cb(len(frames) + 1, len(frames) + 2, "Blending & padding UV seams...")

    tex_bgr = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    filled = np.zeros((tex_size, tex_size), dtype=bool)
    has_color = (accum_w[:, 0] > 1e-6)
    if not np.any(has_color):
        return False, "No texels projected inside the footage frame."

    final_colors = np.clip(accum_bgr[has_color] / accum_w[has_color], 0, 255).astype(np.uint8)
    tex_bgr[vy[has_color], vx[has_color]] = final_colors
    filled[vy[has_color], vx[has_color]] = True

    tex_bgr = _pad_uv_seams(tex_bgr, filled, iterations=10)

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    ok = cv2.imwrite(output_path, tex_bgr)
    if not ok:
        return False, f"Failed to write texture file: {output_path}"

    if progress_cb:
        progress_cb(len(frames) + 2, len(frames) + 2, "Done!")
    return True, f"Baked {tex_size}x{tex_size} texture from {len(frames)} frame(s) -> {os.path.basename(output_path)}"


def assign_redshift_texture_material(mesh_transform: str, texture_path: str) -> Tuple[bool, str]:
    """Create & assign a RedshiftStandardMaterial (or fallback standardSurface) with the baked texture."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False, "No valid Target Mesh."
    if not texture_path or not os.path.isfile(texture_path):
        return False, "Texture file not found."

    # Prefer RedshiftStandardMaterial (per Maya Redshift standard)
    use_redshift = False
    try:
        if not cmds.pluginInfo("redshift4maya", query=True, loaded=True):
            cmds.loadPlugin("redshift4maya", quiet=True)
        use_redshift = "RedshiftStandardMaterial" in (cmds.allNodeTypes() or [])
    except Exception:
        use_redshift = False

    if use_redshift:
        mat = cmds.shadingNode("RedshiftStandardMaterial", asShader=True, name="geoTrack_RS_Mat")
        color_attr = f"{mat}.diffuse_color"
        if cmds.attributeQuery("refl_weight", node=mat, exists=True):
            cmds.setAttr(f"{mat}.refl_weight", 0.1)
    else:
        mat = cmds.shadingNode("standardSurface", asShader=True, name="geoTrack_Mat")
        color_attr = f"{mat}.baseColor"

    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{mat}SG")
    cmds.connectAttr(f"{mat}.outColor", f"{sg}.surfaceShader", force=True)

    file_node = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name="geoTrack_BakedTex")
    p2d = cmds.shadingNode("place2dTexture", asUtility=True, name="geoTrack_P2D")
    for attr in ("coverage", "translateFrame", "rotateFrame", "mirrorU", "mirrorV", "stagger",
                 "wrapU", "wrapV", "repeatUV", "offset", "rotateUV", "noiseUV", "vertexUvOne",
                 "vertexUvTwo", "vertexUvThree", "vertexCameraOne"):
        if cmds.attributeQuery(attr, node=p2d, exists=True) and cmds.attributeQuery(attr, node=file_node, exists=True):
            try:
                cmds.connectAttr(f"{p2d}.{attr}", f"{file_node}.{attr}", force=True)
            except Exception:
                pass
    cmds.connectAttr(f"{p2d}.outUV", f"{file_node}.uv", force=True)
    cmds.connectAttr(f"{p2d}.outUvFilterSize", f"{file_node}.uvFilterSize", force=True)

    cmds.setAttr(f"{file_node}.fileTextureName", texture_path.replace("\\", "/"), type="string")
    cmds.connectAttr(f"{file_node}.outColor", color_attr, force=True)

    cmds.sets(mesh_transform, edit=True, forceElement=sg)
    mat_label = "RedshiftStandardMaterial" if use_redshift else "standardSurface"
    return True, f"Assigned {mat_label} ({mat}) with baked texture to {mesh_transform}."
