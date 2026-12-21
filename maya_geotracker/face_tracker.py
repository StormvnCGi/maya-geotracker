"""Deformable BlendShape Face Tracker v2 (Hybrid MediaPipe 478 + Optical Flow + FACS) for Maya GeoTracker."""

import json
import os
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

import maya.cmds as cmds
import maya.api.OpenMaya as om2
import maya.api.OpenMayaUI as omui2

import maya_geotracker.state as state_mod
from maya_geotracker import camera_utils, mesh_presets, tracker


_EYE_LOOK_TARGETS = frozenset({
    "eyeLookUp_L", "eyeLookUp_R",
    "eyeLookDown_L", "eyeLookDown_R",
    "eyeLookIn_L", "eyeLookIn_R",
    "eyeLookOut_L", "eyeLookOut_R",
    "eyeLookUpLeft", "eyeLookUpRight",
    "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight",
})


def find_blendshape_nodes(mesh_transform: str) -> List[str]:
    """Return all Maya `blendShape` deformer nodes driving `mesh_transform` (excluding Surface Mesh Warp)."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return []
    hist = cmds.listHistory(mesh_transform, pruneDagObjects=True) or []
    return [
        n for n in hist
        if cmds.nodeType(n) == "blendShape" and not n.startswith("geoTrack_surfaceWarpBS")
    ]


def get_blendshape_targets(bs_node: str) -> List[str]:
    """Return ordered list of weight alias names on `bs_node`."""
    if not bs_node or not cmds.objExists(bs_node) or cmds.nodeType(bs_node) != "blendShape":
        return []
    names = cmds.listAttr(f"{bs_node}.w", multi=True) or []
    return [str(n) for n in names if n]


def _default_active_targets(all_targets: List[str]) -> List[str]:
    """Keep all expression targets active by default, leaving gaze `eyeLook*` optional."""
    skin_targets = [t for t in all_targets if t not in _EYE_LOOK_TARGETS]
    return skin_targets if skin_targets else list(all_targets)


def _gaussian_mask(pts: np.ndarray, center: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Compute smooth 3D anisotropic Gaussian falloff in [0, 1] for each vertex."""
    diff = (pts - center.reshape(1, 3)) / np.maximum(radii.reshape(1, 3), 1e-4)
    d2 = np.sum(diff * diff, axis=1)
    return np.exp(-0.5 * np.minimum(d2, 20.0))


def _try_load_ict_facs_specs(
    mesh_transform: str, num_verts: int
) -> Optional[List[Tuple[str, np.ndarray]]]:
    """Load real Light-Stage FACS deltas from `ict_vfx_head_facs.npz` when mesh matches ICT topology."""
    npz_path = mesh_presets.ICT_FACS_NPZ
    if not os.path.isfile(npz_path):
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            t_names = [str(n) for n in data["target_names"].tolist()]
            deltas = np.asarray(data["deltas"], dtype=np.float64)
    except Exception:
        return None

    if deltas.ndim != 3:
        return None

    if cmds.attributeQuery(mesh_presets.SOURCE_VERT_MAP_ATTR, node=mesh_transform, exists=True):
        try:
            raw_map = cmds.getAttr(f"{mesh_transform}.{mesh_presets.SOURCE_VERT_MAP_ATTR}") or ""
            vert_map = json.loads(raw_map)
            if (
                isinstance(vert_map, list)
                and len(vert_map) == num_verts
                and max(vert_map) < deltas.shape[1]
            ):
                sliced = deltas[:, vert_map, :]
                return [(t_names[k], sliced[k]) for k in range(len(t_names))]
        except Exception:
            return None

    preset_id = ""
    if cmds.attributeQuery(mesh_presets.PRESET_ID_ATTR, node=mesh_transform, exists=True):
        preset_id = str(cmds.getAttr(f"{mesh_transform}.{mesh_presets.PRESET_ID_ATTR}") or "")
    if (preset_id == "ict_vfx_head" or num_verts == deltas.shape[1]) and num_verts == deltas.shape[1]:
        return [(t_names[k], deltas[k]) for k in range(len(t_names))]

    return None


def _get_base_mesh_points_zeroed(mesh_transform: str, existing_bs: List[str]) -> np.ndarray:
    """Read local vertex coordinates with any existing blendShape nodes temporarily zeroed/disabled."""
    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)
    saved_env: List[Tuple[str, float, bool]] = []
    try:
        for bs in existing_bs:
            plug = f"{bs}.envelope"
            if cmds.objExists(plug):
                val = float(cmds.getAttr(plug))
                locked = bool(cmds.getAttr(plug, lock=True))
                saved_env.append((plug, val, locked))
                if not locked:
                    cmds.setAttr(plug, 0.0)
        pts_raw = fn_mesh.getPoints(om2.MSpace.kObject)
        return np.asarray(pts_raw, dtype=np.float64)[:, :3].copy()
    finally:
        for plug, val, locked in saved_env:
            if not locked and cmds.objExists(plug):
                try:
                    cmds.setAttr(plug, val)
                except Exception:
                    pass


def create_auto_face_blendshapes(
    mesh_transform: str, replace_existing: bool = False
) -> Tuple[bool, str, List[str]]:
    """Attach full ICT Light-Stage FACS BlendShapes (or procedural fallback) to Target Mesh."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False, "Select a valid Target Mesh (Head / Face Mask) first.", []

    existing = find_blendshape_nodes(mesh_transform)
    if existing and not replace_existing:
        targets = get_blendshape_targets(existing[0])
        state = state_mod.GeoTrackerState.instance()
        state.blendshape_node = existing[0]
        state.blendshape_targets = _default_active_targets(targets)
        state.save_to_scene()
        state.notify()
        return True, f"Using existing blendShape '{existing[0]}' ({len(targets)} targets).", targets

    V0 = _get_base_mesh_points_zeroed(mesh_transform, existing)
    if len(V0) < 20:
        return False, f"Mesh '{mesh_transform}' has too few vertices for facial blendshapes.", []

    if existing and replace_existing:
        for bs_old in existing:
            if cmds.objExists(bs_old):
                try:
                    cmds.delete(bs_old)
                except Exception:
                    pass
        # Preserve reshaped/custom base geometry if upstream Orig differed
        mesh_dag_chk = camera_utils.get_mesh_shape_dag(mesh_transform)
        fn_chk = om2.MFnMesh(mesh_dag_chk)
        V_after = np.asarray(fn_chk.getPoints(om2.MSpace.kObject), dtype=np.float64)[:, :3]
        if len(V_after) == len(V0) and float(np.max(np.abs(V_after - V0))) > 1e-4:
            mp_restore = om2.MPointArray([om2.MPoint(float(p[0]), float(p[1]), float(p[2])) for p in V0])
            fn_chk.setPoints(mp_restore, om2.MSpace.kObject)

    from maya_geotracker import gnm_model
    if gnm_model.is_gnm_mesh(mesh_transform):
        gnm_names, gnm_deltas = gnm_model.load_gnm_expression_basis(core_only=False, mesh_transform=mesh_transform)
        specs = [(gnm_names[k], gnm_deltas[k]) for k in range(len(gnm_names))]
        source_label = "Google GNM OpenXR FACS"
    else:
        ict_specs = _try_load_ict_facs_specs(mesh_transform, len(V0))
        if ict_specs is not None:
            specs = ict_specs
            source_label = "ICT Light-Stage FACS"
        else:
            source_label = "procedural facial"
        bmin = V0.min(axis=0)
        bmax = V0.max(axis=0)
        ext = np.maximum(bmax - bmin, 1e-3)
        x_mid = 0.5 * (bmin[0] + bmax[0])

        central = (
            (np.abs(V0[:, 0] - x_mid) < 0.14 * ext[0])
            & (V0[:, 1] > bmin[1] + 0.25 * ext[1])
            & (V0[:, 1] < bmax[1] - 0.20 * ext[1])
        )
        if np.any(central):
            c_pts = V0[central]
            nose = c_pts[int(np.argmax(c_pts[:, 2]))]
        else:
            nose = np.array([x_mid, bmin[1] + 0.52 * ext[1], bmax[2]], dtype=np.float64)

        front_mask = V0[:, 2] > (nose[2] - 0.45 * ext[2])
        front_pts = V0[front_mask] if np.any(front_mask) else V0
        fmin = front_pts.min(axis=0)
        fmax = front_pts.max(axis=0)

        nx, ny, nz = float(nose[0]), float(nose[1]), float(nose[2])
        S = max(float(bmax[1] - ny), 0.35 * float(ext[1]), 1.0)
        fw = max(float(fmax[0] - fmin[0]), 0.8 * S)

        y_mouth = ny - 0.30 * S
        y_eye = ny + 0.26 * S
        y_brow = ny + 0.43 * S
        z_front = nz - 0.22 * S
        rz = 0.45 * S

        specs = []

        # jawOpen
        hinge = np.array([nx, ny + 0.05 * S, nz - 0.75 * S], dtype=np.float64)
        lip_split = y_mouth + 0.02 * S
        jaw_w = 1.0 / (1.0 + np.exp((V0[:, 1] - lip_split) / max(0.05 * S, 1e-3)))
        jaw_x = np.exp(-0.5 * ((V0[:, 0] - nx) / (0.45 * fw)) ** 2)
        jaw_y_cut = 1.0 / (1.0 + np.exp(((ny - 0.90 * S) - V0[:, 1]) / max(0.12 * S, 1e-3)))
        jaw_z = 1.0 / (1.0 + np.exp(((nz - 0.65 * S) - V0[:, 2]) / max(0.12 * S, 1e-3)))
        jw = (jaw_w * jaw_x * jaw_y_cut * jaw_z)[:, None]
        theta = 0.20
        rel = V0 - hinge.reshape(1, 3)
        ct, st = np.cos(theta), np.sin(theta)
        rot_y = rel[:, 1] * ct - rel[:, 2] * st
        rot_z = rel[:, 1] * st + rel[:, 2] * ct
        jaw_disp = np.zeros_like(V0)
        jaw_disp[:, 1] = (rot_y - rel[:, 1]) - 0.07 * S
        jaw_disp[:, 2] = rot_z - rel[:, 2]
        specs.append(("jawOpen", jaw_disp * jw))

        for side, sgn in (("L", 1.0), ("R", -1.0)):
            c = np.array([nx + sgn * 0.22 * fw, y_mouth, z_front], dtype=np.float64)
            r = np.array([0.16 * fw, 0.14 * S, rz], dtype=np.float64)
            w = _gaussian_mask(V0, c, r)[:, None]
            specs.append((f"mouthSmile_{side}", w * np.array([sgn * 0.09 * fw, 0.10 * S, -0.05 * S], dtype=np.float64)))

        for side, sgn in (("L", 1.0), ("R", -1.0)):
            c = np.array([nx + sgn * 0.20 * fw, y_mouth - 0.02 * S, z_front], dtype=np.float64)
            r = np.array([0.15 * fw, 0.14 * S, rz], dtype=np.float64)
            w = _gaussian_mask(V0, c, r)[:, None]
            specs.append((f"mouthFrown_{side}", w * np.array([-sgn * 0.02 * fw, -0.10 * S, -0.02 * S], dtype=np.float64)))

        for side, sgn in (("L", 1.0), ("R", -1.0)):
            c = np.array([nx + sgn * 0.10 * fw, y_mouth + 0.04 * S, z_front + 0.04 * S], dtype=np.float64)
            r = np.array([0.12 * fw, 0.09 * S, rz], dtype=np.float64)
            w = _gaussian_mask(V0, c, r)[:, None]
            specs.append((f"mouthUpperUp_{side}", w * np.array([0.0, 0.07 * S, 0.02 * S], dtype=np.float64)))

        for side, sgn in (("L", 1.0), ("R", -1.0)):
            c = np.array([nx + sgn * 0.13 * fw, ny - 0.02 * S, z_front + 0.06 * S], dtype=np.float64)
            r = np.array([0.11 * fw, 0.10 * S, rz], dtype=np.float64)
            w = _gaussian_mask(V0, c, r)[:, None]
            specs.append((f"noseSneer_{side}", w * np.array([sgn * 0.02 * fw, 0.08 * S, 0.02 * S], dtype=np.float64)))

        c_puck = np.array([nx, y_mouth, z_front + 0.05 * S], dtype=np.float64)
        r_puck = np.array([0.22 * fw, 0.13 * S, rz], dtype=np.float64)
        w_puck = _gaussian_mask(V0, c_puck, r_puck)[:, None]
        puck_disp = np.zeros_like(V0)
        puck_disp[:, 0] = -(V0[:, 0] - nx) * 0.35
        puck_disp[:, 1] = -(V0[:, 1] - y_mouth) * 0.15
        puck_disp[:, 2] = 0.11 * S
        specs.append(("mouthPucker", w_puck * puck_disp))

        c_bi = np.array([nx, y_brow + 0.02 * S, z_front], dtype=np.float64)
        r_bi = np.array([0.20 * fw, 0.12 * S, rz], dtype=np.float64)
        w_bi = _gaussian_mask(V0, c_bi, r_bi)[:, None]
        specs.append(("browInnerUp", w_bi * np.array([0.0, 0.10 * S, 0.02 * S], dtype=np.float64)))

        for side, sgn in (("L", 1.0), ("R", -1.0)):
            c = np.array([nx + sgn * 0.25 * fw, y_brow, z_front], dtype=np.float64)
            r = np.array([0.19 * fw, 0.11 * S, rz], dtype=np.float64)
            w = _gaussian_mask(V0, c, r)[:, None]
            specs.append((f"browDown_{side}", w * np.array([-sgn * 0.04 * fw, -0.09 * S, 0.015 * S], dtype=np.float64)))

        for side, sgn in (("L", 1.0), ("R", -1.0)):
            c = np.array([nx + sgn * 0.26 * fw, y_eye + 0.04 * S, z_front], dtype=np.float64)
            r = np.array([0.15 * fw, 0.08 * S, rz], dtype=np.float64)
            w = _gaussian_mask(V0, c, r)[:, None]
            specs.append((f"eyeBlink_{side}", w * np.array([0.0, -0.09 * S, 0.025 * S], dtype=np.float64)))

        for side, sgn in (("L", 1.0), ("R", -1.0)):
            c = np.array([nx + sgn * 0.26 * fw, y_eye - 0.03 * S, z_front], dtype=np.float64)
            r = np.array([0.14 * fw, 0.07 * S, rz], dtype=np.float64)
            w = _gaussian_mask(V0, c, r)[:, None]
            specs.append((f"eyeSquint_{side}", w * np.array([0.0, 0.06 * S, 0.015 * S], dtype=np.float64)))

        for side, sgn in (("L", 1.0), ("R", -1.0)):
            c = np.array([nx + sgn * 0.30 * fw, ny - 0.04 * S, z_front], dtype=np.float64)
            r = np.array([0.19 * fw, 0.15 * S, rz], dtype=np.float64)
            w = _gaussian_mask(V0, c, r)[:, None]
            specs.append((f"cheekSquint_{side}", w * np.array([-sgn * 0.03 * fw, 0.08 * S, 0.035 * S], dtype=np.float64)))

    tmp_meshes: List[str] = []
    target_names: List[str] = []
    try:
        for t_name, delta in specs:
            dup = cmds.duplicate(mesh_transform, name=f"__gt_bs_{t_name}")[0]
            dup_dag = camera_utils.get_mesh_shape_dag(dup)
            fn_dup = om2.MFnMesh(dup_dag)
            new_pts = V0 + delta
            mp_arr = om2.MPointArray([om2.MPoint(float(p[0]), float(p[1]), float(p[2])) for p in new_pts])
            fn_dup.setPoints(mp_arr, om2.MSpace.kObject)
            tmp_meshes.append(dup)
            target_names.append(t_name)

        bs_node = cmds.blendShape(*tmp_meshes, mesh_transform, name="geoTrack_faceBS", frontOfChain=True)[0]
        for idx, t_name in enumerate(target_names):
            try:
                cmds.aliasAttr(t_name, f"{bs_node}.w[{idx}]")
            except Exception:
                pass
    finally:
        for tm in tmp_meshes:
            if cmds.objExists(tm):
                try:
                    cmds.delete(tm)
                except Exception:
                    pass

    actual_targets = get_blendshape_targets(bs_node)
    state = state_mod.GeoTrackerState.instance()
    state.blendshape_node = bs_node
    state.blendshape_targets = _default_active_targets(actual_targets)
    state.save_to_scene()
    state.notify()
    return True, f"Created '{bs_node}' with {len(actual_targets)} {source_label} BlendShape targets.", actual_targets


# ---------------------------------------------------------------------------
# 1-Click Face Surface Mask Presets (Tab 2: Masks)
# ---------------------------------------------------------------------------

def get_face_mask_preset_faces(mesh_transform: str, preset_key: str) -> List[int]:
    """Return polygon face indices on an ICT-FaceKit mesh for a facial mask preset."""
    from maya_geotracker import face_reshape

    if not mesh_transform or not cmds.objExists(mesh_transform):
        return []
    if not face_reshape.is_reshapable_mesh(mesh_transform):
        return []

    V_neu, _ = face_reshape.load_identity_basis(mesh_transform)
    slots, v_ids = face_reshape.get_mesh_68_landmark_indices(mesh_transform)
    slot_map = {int(s): V_neu[int(v)] for s, v in zip(slots, v_ids)}

    def _pts(indices: List[int]) -> Optional[np.ndarray]:
        pts = [slot_map[i] for i in indices if i in slot_map]
        return np.asarray(pts, dtype=np.float64) if pts else None

    brows = _pts(list(range(17, 27)))
    r_eye = _pts(list(range(36, 42)))
    l_eye = _pts(list(range(42, 48)))
    nose_bridge = _pts(list(range(27, 31)))
    nose_wing = _pts(list(range(31, 36)))
    mouth = _pts(list(range(48, 68)))

    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)
    n_polys = int(fn_mesh.numPolygons)
    face_centers = np.zeros((n_polys, 3), dtype=np.float64)
    for fi in range(n_polys):
        v_list = list(fn_mesh.getPolygonVertices(fi))
        face_centers[fi] = np.mean(V_neu[v_list], axis=0)

    mask = np.zeros(n_polys, dtype=bool)
    keys = {"hair_forehead", "eyes", "mouth_nose"} if preset_key == "rigid_face" else {preset_key}

    if "hair_forehead" in keys and brows is not None:
        y_brow_low = float(np.min(brows[:, 1]))
        if r_eye is not None and l_eye is not None:
            eye_top = float(max(np.max(r_eye[:, 1]), np.max(l_eye[:, 1])))
            y_cut = eye_top + 0.45 * max(0.3, y_brow_low - eye_top)
        else:
            y_cut = y_brow_low - 0.35
        mask |= face_centers[:, 1] >= y_cut
        # On full Head meshes, also mask side/back hair and lower neck behind ears & below chin.
        # Use IOD-proportional offsets so ICT (~4.24 cm) and GNM (~6.26 cm) scale identically.
        # Skip back-of-head/neck cut on `Face Mask (Google GNM)` since it has no back or neck.
        preset_id_m = ""
        if cmds.attributeQuery(mesh_presets.PRESET_ID_ATTR, node=mesh_transform, exists=True):
            preset_id_m = str(cmds.getAttr(f"{mesh_transform}.{mesh_presets.PRESET_ID_ATTR}") or "")
        from maya_geotracker import gnm_model as _gnm_m
        iod = (
            float(np.linalg.norm(l_eye.mean(axis=0) - r_eye.mean(axis=0)))
            if (r_eye is not None and l_eye is not None)
            else 4.24
        )
        if preset_id_m != _gnm_m.GNM_FACE_MASK_PRESET_ID and float(V_neu[:, 2].min()) < -0.45 * iod:
            if r_eye is not None and l_eye is not None:
                eye_z_min = float(min(np.min(r_eye[:, 2]), np.min(l_eye[:, 2])))
                mask |= face_centers[:, 2] < (eye_z_min - 0.62 * iod)
            elif brows is not None:
                mask |= face_centers[:, 2] < (float(np.min(brows[:, 2])) - 0.66 * iod)
            chin = slot_map.get(8)
            if chin is not None:
                mask |= face_centers[:, 1] < (float(chin[1]) - 0.15 * iod)

    if "eyes" in keys:
        for eye_pts in (r_eye, l_eye):
            if eye_pts is None or len(eye_pts) < 4:
                continue
            ec = eye_pts.mean(axis=0)
            rx = max(0.75, 0.72 * float(eye_pts[:, 0].max() - eye_pts[:, 0].min()))
            ry = max(0.48, 1.35 * float(eye_pts[:, 1].max() - eye_pts[:, 1].min()))
            rz = max(1.2, 1.6 * rx)
            d2 = (
                ((face_centers[:, 0] - ec[0]) / rx) ** 2
                + ((face_centers[:, 1] - ec[1]) / ry) ** 2
                + ((face_centers[:, 2] - ec[2]) / rz) ** 2
            )
            mask |= d2 <= 1.0

    if "mouth_nose" in keys and mouth is not None:
        mc = mouth.mean(axis=0)
        mw = max(1.6, 0.5 * float(mouth[:, 0].max() - mouth[:, 0].min()))
        mh = max(0.65, 0.5 * float(mouth[:, 1].max() - mouth[:, 1].min()))
        # Lips, mouth corners, nasolabial pad & chin pad
        d2_m = (
            ((face_centers[:, 0] - mc[0]) / (1.55 * mw)) ** 2
            + ((face_centers[:, 1] - (mc[1] - 0.25 * mh)) / (2.35 * mh)) ** 2
            + ((face_centers[:, 2] - mc[2]) / (1.9 * mw)) ** 2
        )
        mask |= d2_m <= 1.0
        # Soft chin pad below mouth (keeps cheeks/jaw sides clean)
        mask |= (
            (np.abs(face_centers[:, 0] - mc[0]) <= 1.35 * mw)
            & (face_centers[:, 1] <= mc[1])
            & (face_centers[:, 2] >= mc[2] - 1.6 * mw)
        )
        if nose_wing is not None:
            nw_c = nose_wing.mean(axis=0)
            nw_w = max(0.65, 0.5 * float(nose_wing[:, 0].max() - nose_wing[:, 0].min()))
            y_bridge_cut = (
                float(np.mean(nose_bridge[:, 1])) if nose_bridge is not None else nw_c[1] + 1.2 * nw_w
            )
            d2_nw = (
                ((face_centers[:, 0] - nw_c[0]) / (1.55 * nw_w)) ** 2
                + ((face_centers[:, 1] - (nw_c[1] + 0.20 * nw_w)) / (1.35 * nw_w)) ** 2
                + ((face_centers[:, 2] - nw_c[2]) / (1.8 * nw_w)) ** 2
            )
            mask |= (d2_nw <= 1.0) & (face_centers[:, 1] <= y_bridge_cut)

    # On Google GNM Head, exclude internal eyeballs/teeth/gums/tongue on eyes, mouth_nose & rigid_face
    if face_reshape.get_head_model_type(mesh_transform) == "gnm":
        from maya_geotracker import gnm_model
        int_m = gnm_model.get_gnm_internal_mask(mesh_transform=mesh_transform)
        if np.any(int_m) and ("eyes" in keys or "mouth_nose" in keys or preset_key == "rigid_face"):
            for fi in range(n_polys):
                v_list = list(fn_mesh.getPolygonVertices(fi))
                if any(int_m[vi] for vi in v_list):
                    mask[fi] = True

    return [int(i) for i in np.where(mask)[0].tolist()]


def apply_face_mask_preset(
    mesh_transform: str, preset_key: str, replace: bool = False
) -> Tuple[bool, str, int]:
    """Exclude faces for a facial region preset in `GeoTrackerState.excluded_faces`."""
    faces = get_face_mask_preset_faces(mesh_transform, preset_key)
    if not faces:
        return False, "Face Mask Presets require 'Head (VFX Clean)' or 'Face Mask (VFX Front)'.", 0

    state = state_mod.GeoTrackerState.instance()
    if replace:
        merged = sorted(set(faces))
    else:
        merged = sorted(set(state.excluded_faces) | set(faces))
    state.excluded_faces = merged
    labels = {
        "hair_forehead": "Hair / Forehead",
        "eyes": "Eyes / Eyelids",
        "mouth_nose": "Mouth / Nose Wings",
        "rigid_face": "Auto Rigid Face (Keep Nose Bridge & Cheeks)",
    }
    lbl = labels.get(preset_key, preset_key)
    msg = f"Surface Mask '{lbl}': {len(merged)} excluded faces total."
    state.last_status = msg
    state.save_to_scene()
    state.notify()
    return True, msg, len(merged)


# ---------------------------------------------------------------------------
# BlendShape Delta Extraction & Visibility-Gated Optical Flow Sampling
# ---------------------------------------------------------------------------

def extract_blendshape_deltas(
    mesh_transform: str,
    bs_node: str,
    target_names: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract base local vertices V0 (N, 3) and per-target vertex deltas (K, N, 3) from `bs_node`."""
    all_targets = get_blendshape_targets(bs_node)
    if not all_targets:
        raise RuntimeError(f"BlendShape '{bs_node}' has no targets.")

    saved_vals: Dict[str, float] = {}
    for t in all_targets:
        plug = f"{bs_node}.{t}"
        saved_vals[t] = float(cmds.getAttr(plug))

    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)

    broken_conns: List[Tuple[str, str]] = []
    try:
        for t in all_targets:
            plug = f"{bs_node}.{t}"
            src = cmds.listConnections(plug, source=True, destination=False, plugs=True) or []
            if src:
                cmds.disconnectAttr(src[0], plug)
                broken_conns.append((src[0], plug))
            if not cmds.getAttr(plug, lock=True):
                cmds.setAttr(plug, 0.0)

        V0 = np.asarray(fn_mesh.getPoints(om2.MSpace.kObject), dtype=np.float64)[:, :3].copy()
        num_v = len(V0)
        deltas = np.zeros((len(target_names), num_v, 3), dtype=np.float64)

        for k, t in enumerate(target_names):
            plug = f"{bs_node}.{t}"
            if cmds.objExists(plug) and not cmds.getAttr(plug, lock=True):
                cmds.setAttr(plug, 1.0)
                Vk = np.asarray(fn_mesh.getPoints(om2.MSpace.kObject), dtype=np.float64)[:, :3]
                deltas[k] = Vk - V0
                cmds.setAttr(plug, 0.0)
    finally:
        for t, val in saved_vals.items():
            plug = f"{bs_node}.{t}"
            try:
                if not cmds.getAttr(plug, lock=True):
                    cmds.setAttr(plug, val)
            except Exception:
                pass
        for src_p, dst_p in broken_conns:
            try:
                cmds.connectAttr(src_p, dst_p, force=True)
            except Exception:
                pass

    max_disp = np.max(np.linalg.norm(deltas, axis=2), axis=0)
    active_vert_mask = max_disp > 1e-4
    return V0, deltas, active_vert_mask


def _build_deforming_region_mask(
    mesh_transform: str,
    camera_transform: str,
    K_img: np.ndarray,
    img_w: int,
    img_h: int,
    active_vert_mask: np.ndarray,
    excluded_faces: Optional[List[int]] = None,
    min_ndotv: float = 0.25,
) -> np.ndarray:
    """Rasterize well-facing triangles touching deforming blendshape vertices into a uint8 mask."""
    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)
    pts = fn_mesh.getPoints(om2.MSpace.kObject)
    if len(pts) == 0:
        return np.zeros((img_h, img_w), dtype=np.uint8)

    scale = camera_utils.get_mesh_scale(mesh_transform)
    R_cv, t_cv = camera_utils.get_object_to_cv_cam(mesh_transform, camera_transform)
    pts_np = np.asarray(pts, dtype=np.float64)[:, :3] * scale
    pts_cv = (R_cv @ pts_np.T) + t_cv

    tri_idx, tri_face_ids = tracker._get_cached_mesh_topology(fn_mesh, mesh_dag)
    if len(tri_idx) == 0:
        return np.zeros((img_h, img_w), dtype=np.uint8)

    z = pts_cv[2, :]
    valid = z > 1e-4
    tri_active = (
        active_vert_mask[tri_idx[:, 0]]
        | active_vert_mask[tri_idx[:, 1]]
        | active_vert_mask[tri_idx[:, 2]]
    )
    tri_valid = valid[tri_idx[:, 0]] & valid[tri_idx[:, 1]] & valid[tri_idx[:, 2]] & tri_active
    if excluded_faces:
        tri_valid = tri_valid & (~np.isin(tri_face_ids, np.asarray(excluded_faces, dtype=np.int32)))

    tri_idx = tri_idx[tri_valid]
    if len(tri_idx) == 0:
        return np.zeros((img_h, img_w), dtype=np.uint8)

    p0_cv = pts_cv[:, tri_idx[:, 0]].T
    p1_cv = pts_cv[:, tri_idx[:, 1]].T
    p2_cv = pts_cv[:, tri_idx[:, 2]].T
    tri_nrm = np.cross(p1_cv - p0_cv, p2_cv - p0_cv)
    tri_nrm /= np.maximum(np.linalg.norm(tri_nrm, axis=1, keepdims=True), 1e-8)
    tri_c = (p0_cv + p1_cv + p2_cv) / 3.0
    v_dir = -tri_c / np.maximum(np.linalg.norm(tri_c, axis=1, keepdims=True), 1e-8)
    ndotv = np.sum(tri_nrm * v_dir, axis=1)
    well_facing = ndotv >= float(min_ndotv)
    if int(np.sum(well_facing)) >= max(8, int(0.10 * len(tri_idx))):
        tri_idx = tri_idx[well_facing]
    else:
        front = ndotv > 0.0
        if int(np.sum(front)) >= max(1, int(0.15 * len(tri_idx))):
            tri_idx = tri_idx[front]

    z_safe = np.where(valid, z, 1.0)
    u = np.where(valid, K_img[0, 0] * (pts_cv[0, :] / z_safe) + K_img[0, 2], -1000.0)
    v = np.where(valid, K_img[1, 1] * (pts_cv[1, :] / z_safe) + K_img[1, 2], -1000.0)

    ux = u[tri_idx]
    vy = v[tri_idx]
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    span = np.maximum(ux.max(axis=1) - ux.min(axis=1), vy.max(axis=1) - vy.min(axis=1))
    tiny = span <= 3.0
    if np.any(tiny):
        tx_t = ux[tiny]
        ty_t = vy[tiny]
        all_x = np.clip(np.round(np.hstack([tx_t, tx_t.mean(axis=1, keepdims=True)])).astype(np.int32).ravel(), 0, img_w - 1)
        all_y = np.clip(np.round(np.hstack([ty_t, ty_t.mean(axis=1, keepdims=True)])).astype(np.int32).ravel(), 0, img_h - 1)
        mask[all_y, all_x] = 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))

    large = ~tiny
    if np.any(large):
        polys = np.round(np.stack([ux[large], vy[large]], axis=-1)).astype(np.int32)
        for tri in polys:
            cv2.fillConvexPoly(mask, tri, 255)

    eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return eroded if cv2.countNonZero(eroded) > 120 else mask


def _bin_points_spatially(
    pts_2d: np.ndarray, mask: np.ndarray, grid_n: int = 8, max_per_cell: int = 3
) -> np.ndarray:
    """Keep spatially balanced corners across the active mask so eyelashes/hair never dominate."""
    if len(pts_2d) <= max_per_cell * 4:
        return pts_2d
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return pts_2d
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    cell_w = max(4.0, (x1 - x0 + 1.0) / float(grid_n))
    cell_h = max(4.0, (y1 - y0 + 1.0) / float(grid_n))
    counts: Dict[Tuple[int, int], int] = {}
    kept = []
    for pt in pts_2d:
        cx = int((pt[0] - x0) / cell_w)
        cy = int((pt[1] - y0) / cell_h)
        key = (cx, cy)
        c = counts.get(key, 0)
        if c < max_per_cell:
            counts[key] = c + 1
            kept.append(pt)
    return np.asarray(kept, dtype=np.float64) if kept else pts_2d


def _sample_deforming_features(
    mesh_transform: str,
    camera_transform: str,
    gray_img: np.ndarray,
    K_img: np.ndarray,
    V0: np.ndarray,
    deltas: np.ndarray,
    active_vert_mask: np.ndarray,
    excluded_faces: Optional[List[int]],
    occ_mask_2d: Optional[np.ndarray],
    occlusion_meshes: Optional[List[str]],
    dist_coeffs: Optional[np.ndarray],
    max_features: int = 240,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample balanced image corners & grid points on visible deforming surface."""
    img_h, img_w = gray_img.shape[:2]
    mask = _build_deforming_region_mask(
        mesh_transform,
        camera_transform,
        K_img,
        img_w,
        img_h,
        active_vert_mask,
        excluded_faces=excluded_faces,
        min_ndotv=0.25,
    )
    if occ_mask_2d is not None:
        mask[occ_mask_2d > 0] = 0

    corners = cv2.goodFeaturesToTrack(
        gray_img, maxCorners=max_features, qualityLevel=0.008, minDistance=5, mask=mask, blockSize=7
    )
    pts_list: List[np.ndarray] = []
    if corners is not None and len(corners) > 0:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 25, 0.01)
        corners = cv2.cornerSubPix(gray_img, corners, (5, 5), (-1, -1), crit)
        c_pts = _bin_points_spatially(corners.reshape(-1, 2).astype(np.float64), mask, grid_n=8, max_per_cell=3)
        pts_list.append(c_pts)

    ys, xs = np.where(mask > 0)
    if len(xs) > 0:
        stride = max(1, len(xs) // 90)
        grid_pts = np.column_stack([xs[::stride], ys[::stride]]).astype(np.float64)
        pts_list.append(grid_pts)

    if not pts_list:
        k_cnt = deltas.shape[0]
        return np.empty((0, 3)), np.empty((0, k_cnt, 3)), np.empty((0, 2))

    pts_2d = np.vstack(pts_list)

    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)
    mesh_accel = fn_mesh.autoUniformGridParams()
    scale = camera_utils.get_mesh_scale(mesh_transform)

    M_cam_world = camera_utils.get_world_matrix_col(camera_transform)
    M_mesh_world = camera_utils.mmatrix_to_col_np(mesh_dag.inclusiveMatrix())
    M_mesh_inv = camera_utils.mmatrix_to_col_np(mesh_dag.inclusiveMatrixInverse())
    M_cam_to_local = M_mesh_inv @ M_cam_world

    cam_origin_world = M_cam_world[:3, 3]
    cam_origin_local = M_cam_to_local[:3, 3]
    local_origin_fp = om2.MFloatPoint(
        float(cam_origin_local[0]), float(cam_origin_local[1]), float(cam_origin_local[2])
    )
    blockers = tracker._prepare_3d_blockers(occlusion_meshes or [], mesh_transform, M_cam_world)

    rays_xy = camera_utils.undistort_pixels_to_rays(pts_2d, K_img, dist_coeffs)
    rays_maya_cam = np.column_stack([rays_xy[:, 0], -rays_xy[:, 1], np.full(len(rays_xy), -1.0)])
    rays_local = (M_cam_to_local[:3, :3] @ rays_maya_cam.T).T
    norms = np.linalg.norm(rays_local, axis=1, keepdims=True)
    valid_ray = norms[:, 0] > 1e-8
    rays_local = np.divide(rays_local, np.where(norms > 1e-8, norms, 1.0))

    excluded_set = set(excluded_faces) if excluded_faces else set()
    p0_out: List[np.ndarray] = []
    d_out: List[np.ndarray] = []
    img_out: List[List[float]] = []

    for i in range(len(pts_2d)):
        if not valid_ray[i]:
            continue
        rl = rays_local[i]
        local_dir_fv = om2.MFloatVector(float(rl[0]), float(rl[1]), float(rl[2]))
        hit = fn_mesh.closestIntersection(
            local_origin_fp, local_dir_fv, om2.MSpace.kObject, 1e6, False, accelParams=mesh_accel
        )
        if hit is None:
            continue
        hit_pt, hit_param, hit_face, hit_tri, bary1, bary2 = hit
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
                    om2.MSpace.kObject, 1e6, False, accelParams=b_accel,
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

        v0, v1, v2 = fn_mesh.getPolygonTriangleVertices(hit_face, hit_tri)
        b0 = float(bary1)
        b1 = float(bary2)
        b2 = 1.0 - b0 - b1

        p0_loc = (b0 * V0[v0] + b1 * V0[v1] + b2 * V0[v2]) * scale
        d_loc = (b0 * deltas[:, v0] + b1 * deltas[:, v1] + b2 * deltas[:, v2]) * scale
        if float(np.max(np.linalg.norm(d_loc, axis=1))) < 1e-4:
            continue

        p0_out.append(p0_loc)
        d_out.append(d_loc)
        img_out.append([float(pts_2d[i, 0]), float(pts_2d[i, 1])])

    if not p0_out:
        k_cnt = deltas.shape[0]
        return np.empty((0, 3)), np.empty((0, k_cnt, 3)), np.empty((0, 2))
    return (
        np.array(p0_out, dtype=np.float64),
        np.array(d_out, dtype=np.float64),
        np.array(img_out, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Hybrid Expression Solver (MediaPipe 478 + Optical Flow + Soft Symmetry + Micro-Pose)
# ---------------------------------------------------------------------------

def _pair_lr_targets(target_names: List[str]) -> List[Tuple[int, int, float]]:
    """Return list of `(idx_L, idx_R, strength)` symmetry pairs."""
    idx_map = {n: i for i, n in enumerate(target_names)}
    pairs: List[Tuple[int, int, float]] = []
    seen = set()
    for i, name in enumerate(target_names):
        if i in seen:
            continue
        partner = None
        if name.endswith("_L"):
            partner = name[:-2] + "_R"
        elif name.endswith("_l"):
            partner = name[:-2] + "_r"
        elif name.endswith("Left"):
            partner = name[:-4] + "Right"
        elif name.endswith("_left"):
            partner = name[:-5] + "_right"
        if partner and partner in idx_map:
            j = idx_map[partner]
            seen.add(i)
            seen.add(j)
            low = name.lower()
            if "eyeblink" in low or "eyes_closed" in low:
                mult = 0.08
            elif "mouthsmile" in low or "mouthfrown" in low or "mouthstretch" in low or "lip_corner" in low:
                mult = 0.25
            else:
                mult = 0.55
            pairs.append((i, j, mult))
    return pairs


def _rodrigues_and_jac(dr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return 3x3 rotation matrix R(dr) and numerical-precision dR/d(dr) of shape (3, 3, 3)."""
    R, _ = cv2.Rodrigues(dr.reshape(3, 1))
    eps = 1e-6
    dR = np.empty((3, 3, 3), dtype=np.float64)
    for a in range(3):
        dp = dr.copy()
        dm = dr.copy()
        dp[a] += eps
        dm[a] -= eps
        Rp, _ = cv2.Rodrigues(dp.reshape(3, 1))
        Rm, _ = cv2.Rodrigues(dm.reshape(3, 1))
        dR[a] = (Rp - Rm) / (2.0 * eps)
    return R, dR


def _build_ict_landmark_evaluator(
    mesh_transform: str,
    V0: np.ndarray,
    deltas: np.ndarray,
    excluded_faces: Optional[List[int]],
    rigid_boost: float = 1.0,
) -> Optional[dict]:
    """Precompute neutral-space 3D landmark positions, deltas, and vertex normals for ICT meshes."""
    from maya_geotracker import face_reshape

    if not face_reshape.is_reshapable_mesh(mesh_transform):
        return None
    dense_map = face_reshape._get_mesh_dense_landmark_mapping(mesh_transform)
    if dense_map is None:
        return None

    scale = camera_utils.get_mesh_scale(mesh_transform)
    tv = dense_map["tri_verts"]
    tb = dense_map["tri_bary"]
    mp_idx = dense_map["mp_indices"]
    lm_w = dense_map["weights"].copy()
    is_expr = dense_map["is_expr_sens"]
    is_contour = dense_map["is_contour"]
    is_rigid_core = (~is_expr) & (~is_contour)
    lm_w = np.where(is_rigid_core, lm_w * float(rigid_boost), lm_w)
    lm_w = np.where(is_expr, lm_w * 1.5, lm_w)
    lm_w = np.where(is_contour, lm_w * 0.45, lm_w)

    p0_lm = (
        tb[:, 0:1] * V0[tv[:, 0]]
        + tb[:, 1:2] * V0[tv[:, 1]]
        + tb[:, 2:3] * V0[tv[:, 2]]
    ) * scale  # (L, 3)

    d_lm = (
        tb[:, 0:1, None] * np.transpose(deltas[:, tv[:, 0], :], (1, 0, 2))
        + tb[:, 1:2, None] * np.transpose(deltas[:, tv[:, 1], :], (1, 0, 2))
        + tb[:, 2:3, None] * np.transpose(deltas[:, tv[:, 2], :], (1, 0, 2))
    ) * scale  # (L, K, 3)

    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)
    tri_idx, tri_face_ids = tracker._get_cached_mesh_topology(fn_mesh, mesh_dag)
    vn_local = face_reshape._compute_smooth_vertex_normals(V0 * scale, tri_idx) if len(tri_idx) else np.zeros_like(V0)
    lm_nrm = tb[:, 0:1] * vn_local[tv[:, 0]] + tb[:, 1:2] * vn_local[tv[:, 1]] + tb[:, 2:3] * vn_local[tv[:, 2]]
    lm_nrm /= np.maximum(np.linalg.norm(lm_nrm, axis=1, keepdims=True), 1e-8)

    # Mark landmarks sitting inside excluded Surface Mask faces
    lm_excluded = np.zeros(len(tv), dtype=bool)
    if excluded_faces and len(tri_idx) > 0:
        excl_set = set(int(f) for f in excluded_faces)
        excl_vert = np.zeros(len(V0), dtype=bool)
        for t_row, fid in zip(tri_idx, tri_face_ids):
            if int(fid) in excl_set:
                excl_vert[t_row[0]] = True
                excl_vert[t_row[1]] = True
                excl_vert[t_row[2]] = True
        lm_excluded = excl_vert[tv[:, 0]] & excl_vert[tv[:, 1]] & excl_vert[tv[:, 2]]

    return {
        "backend": str(dense_map.get("backend", "MP478")),
        "mp_indices": mp_idx,
        "p0_lm": p0_lm,
        "d_lm": d_lm,
        "lm_nrm": lm_nrm,
        "lm_w": lm_w,
        "lm_excluded": lm_excluded,
        "is_expr": is_expr,
    }


def _compute_lm_vis_weights(
    lm_eval: dict,
    R_cv: np.ndarray,
    t_cv: np.ndarray,
    K_img: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
    w_eval: np.ndarray,
    occ_mask_2d: Optional[np.ndarray],
    img_w: int,
    img_h: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute per-landmark visibility weights, current projected UV, and yaw angle (deg)."""
    P_loc = lm_eval["p0_lm"] + np.einsum("k,mkc->mc", w_eval, lm_eval["d_lm"])
    P_cv = (P_loc @ R_cv.T) + t_cv.reshape(1, 3)
    v_dir = -P_cv / np.maximum(np.linalg.norm(P_cv, axis=1, keepdims=True), 1e-6)
    n_cv = lm_eval["lm_nrm"] @ R_cv.T
    ndotv = np.sum(n_cv * v_dir, axis=1)

    vis = np.clip((ndotv - 0.10) / 0.25, 0.15, 1.0)
    vis = np.where(P_cv[:, 2] > 1e-3, vis, 0.0)
    vis = np.where(lm_eval["lm_excluded"], 0.0, vis)

    rv, _ = cv2.Rodrigues(R_cv)
    proj, _ = cv2.projectPoints(P_loc, rv, t_cv.reshape(3, 1), K_img, dist_coeffs)
    proj_uv = proj.reshape(-1, 2)

    if occ_mask_2d is not None:
        ux = np.round(proj_uv[:, 0]).astype(np.int32)
        vy = np.round(proj_uv[:, 1]).astype(np.int32)
        in_b = (ux >= 0) & (ux < img_w) & (vy >= 0) & (vy < img_h)
        occ_hit = np.zeros(len(proj_uv), dtype=bool)
        occ_hit[in_b] = occ_mask_2d[vy[in_b], ux[in_b]] > 0
        vis = np.where(occ_hit, 0.0, vis)

    fwd_cv = R_cv[:, 2]
    yaw_deg = float(np.degrees(np.arctan2(fwd_cv[0], -fwd_cv[2])))
    return lm_eval["lm_w"] * vis, proj_uv, yaw_deg


def _calibrate_neutral_static_offsets(
    lm_eval: Optional[dict],
    mesh_transform: str,
    cam_transform: str,
    img_plane: str,
    neutral_frame: int,
    w_neutral: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
    occ_mask_fn: Callable[[int, int, int], Optional[np.ndarray]],
) -> Optional[dict]:
    """Measure static neutral-frame offset `(obs - proj) / face_px_scale` so neutral stays zero."""
    from maya_geotracker import face_reshape

    if lm_eval is None:
        return None
    img_path = tracker.resolve_image_path_for_frame(img_plane, int(neutral_frame))
    if not img_path:
        return None
    bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    target_be = str(lm_eval.get("backend", "MP478"))
    det = face_reshape.detect_dense_landmarks_with_crop(bgr, preferred_backend=target_be)
    if det is None or det[4] != target_be:
        return None
    _bbox, pts_img, _crop_xyz, _lm5, _backend = det
    img_h, img_w = bgr.shape[:2]

    cmds.currentTime(int(neutral_frame), edit=True)
    K_neu = tracker.get_image_plate_intrinsics(cam_transform, img_w, img_h)
    R_neu, t_neu = camera_utils.get_object_to_cv_cam(mesh_transform, cam_transform)
    occ_neu = occ_mask_fn(int(neutral_frame), img_w, img_h)
    wt_neu, proj_neu, yaw_neu = _compute_lm_vis_weights(
        lm_eval, R_neu, t_neu, K_neu, dist_coeffs, w_neutral, occ_neu, img_w, img_h
    )
    obs_neu = pts_img[lm_eval["mp_indices"]]
    face_px_scale = max(40.0, float(max(obs_neu[:, 0].ptp(), obs_neu[:, 1].ptp())))
    off_norm = np.clip((obs_neu - proj_neu) / face_px_scale, -0.10, 0.10)
    off_norm[wt_neu <= 1e-4] = 0.0
    return {
        "offset_norm": off_norm,
        "yaw_deg": yaw_neu,
    }


def _solve_hybrid_expression_step(
    K_next: np.ndarray,
    R_next: np.ndarray,
    t_next: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
    w_prev: np.ndarray,
    w_neutral: np.ndarray,
    smooth_reg: float,
    neutral_reg: float,
    lr_pairs: List[Tuple[int, int, float]],
    symmetry_coupling: bool,
    solve_micro_pose: bool,
    # Optical Flow observation block (optional)
    flow_p0: Optional[np.ndarray],
    flow_d: Optional[np.ndarray],
    flow_obs: Optional[np.ndarray],
    flow_weight: float,
    # MediaPipe 478 observation block (optional)
    lm_p0: Optional[np.ndarray],
    lm_d: Optional[np.ndarray],
    lm_obs: Optional[np.ndarray],
    lm_weights: Optional[np.ndarray],
    yaw_deg: float,
    joint_pose_mode: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve `[w, (dr_nuis, dt_nuis)]` using analytical Jacobian Soft-L1 TRF."""
    k_cnt = len(w_prev)

    # Stack active 2D observation blocks
    p0_blocks = []
    d_blocks = []
    obs_blocks = []
    wt_blocks = []

    if lm_p0 is not None and lm_d is not None and lm_obs is not None and lm_weights is not None and len(lm_p0) > 0:
        valid_lm = lm_weights > 1e-4
        if np.any(valid_lm):
            p0_blocks.append(lm_p0[valid_lm])
            d_blocks.append(lm_d[valid_lm])
            obs_blocks.append(lm_obs[valid_lm])
            wt_blocks.append(lm_weights[valid_lm])

    if flow_p0 is not None and flow_d is not None and flow_obs is not None and len(flow_p0) > 0:
        p0_blocks.append(flow_p0)
        d_blocks.append(flow_d)
        obs_blocks.append(flow_obs)
        wt_blocks.append(np.full(len(flow_p0), float(flow_weight), dtype=np.float64))

    if not p0_blocks:
        return w_prev.copy(), np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    P0_loc = np.vstack(p0_blocks)     # (M, 3)
    D_loc = np.vstack(d_blocks)       # (M, K, 3)
    OBS_uv = np.vstack(obs_blocks)    # (M, 2)
    WT = np.concatenate(wt_blocks)    # (M,)
    m_pts = len(P0_loc)

    P0_base_cv = (P0_loc @ R_next.T) + t_next.reshape(1, 3)
    C_cv = np.mean(P0_base_cv, axis=0)
    P0_centered = P0_base_cv - C_cv.reshape(1, 3)
    D_base_cv = np.einsum("mka,ba->mkb", D_loc, R_next)

    fx, fy = float(K_next[0, 0]), float(K_next[1, 1])
    cx, cy = float(K_next[0, 2]), float(K_next[1, 2])
    has_dist = dist_coeffs is not None
    k1 = float(dist_coeffs[0]) if has_dist else 0.0
    k2 = float(dist_coeffs[1]) if has_dist else 0.0

    # Per-target Jacobian pixel sensitivity at w_prev (normalizes damping fairly across big & small regions)
    w0_clip = np.clip(w_prev, 0.0, 1.0).astype(np.float64)
    P_init_cv = P0_base_cv + np.einsum("k,mkc->mc", w0_clip, D_base_cv)
    z0 = np.maximum(P_init_cv[:, 2], 1e-4)
    inv_z0 = 1.0 / z0
    xn0 = P_init_cv[:, 0] * inv_z0
    yn0 = P_init_cv[:, 1] * inv_z0
    Ju0 = np.stack([fx * inv_z0, np.zeros_like(z0), -fx * xn0 * inv_z0], axis=1)
    Jv0 = np.stack([np.zeros_like(z0), fy * inv_z0, -fy * yn0 * inv_z0], axis=1)
    Ju_w0 = np.einsum("mc,mkc->mk", Ju0, D_base_cv) * WT[:, None]
    Jv_w0 = np.einsum("mc,mkc->mk", Jv0, D_base_cv) * WT[:, None]
    sens_k = np.sqrt(np.sum(Ju_w0 * Ju_w0 + Jv_w0 * Jv_w0, axis=0))
    sens_eff = np.maximum(sens_k, 12.0)

    sm_vec = float(smooth_reg) * sens_eff * 1.15
    nu_vec = float(neutral_reg) * sens_eff * 1.25

    sym_pairs_eff: List[Tuple[int, int, float]] = []
    if symmetry_coupling and lr_pairs:
        yaw_boost = 1.0 + 1.2 * min(1.0, max(0.0, abs(yaw_deg) - 14.0) / 28.0)
        for iL, iR, mult in lr_pairs:
            s_pair = 0.5 * (sens_eff[iL] + sens_eff[iR])
            w_sym = float(mult) * 0.28 * yaw_boost * s_pair
            if w_sym > 1e-4:
                sym_pairs_eff.append((iL, iR, w_sym))

    n_sym = len(sym_pairs_eff)
    n_pose = 6 if solve_micro_pose else 0
    n_vars = k_cnt + n_pose
    n_res = m_pts * 2 + k_cnt * 2 + n_sym + n_pose

    depth_ref = max(10.0, float(C_cv[2]))
    # Compute Jacobian-normalized per-axis L2 pose priors so tz/ry cannot wobble
    P_cent0 = P_init_cv - C_cv.reshape(1, 3)
    sens_rot = np.empty(3, dtype=np.float64)
    for a in range(3):
        e_a = np.zeros(3, dtype=np.float64)
        e_a[a] = 1.0
        dP_dr_a = np.cross(e_a, P_cent0)
        J_r_u = np.sum(Ju0 * dP_dr_a, axis=1) * WT
        J_r_v = np.sum(Jv0 * dP_dr_a, axis=1) * WT
        sens_rot[a] = max(50.0, float(np.sqrt(np.sum(J_r_u * J_r_u + J_r_v * J_r_v))))
    sens_trans = np.array([
        max(10.0, float(np.sqrt(np.sum((Ju0[:, a] * WT) ** 2 + (Jv0[:, a] * WT) ** 2))))
        for a in range(3)
    ], dtype=np.float64)
    tz_ref_sens = max(sens_trans[2], 0.35 * 0.5 * (sens_trans[0] + sens_trans[1]))
    if joint_pose_mode:
        rot_prior_vec = 0.45 * sens_rot
        trans_prior_vec = np.array([
            0.30 * sens_trans[0],
            0.30 * sens_trans[1],
            1.20 * tz_ref_sens,
        ], dtype=np.float64)
        dr_lim = 0.18
        dt_lim = 0.08 * depth_ref
    else:
        rot_prior_vec = 0.85 * sens_rot
        trans_prior_vec = np.array([
            0.75 * sens_trans[0],
            0.75 * sens_trans[1],
            1.60 * tz_ref_sens,
        ], dtype=np.float64)
        dr_lim = 0.08
        dt_lim = 0.04 * depth_ref

    huber_delta = 2.5

    x0 = np.zeros(n_vars, dtype=np.float64)
    x0[:k_cnt] = w0_clip
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)
    if solve_micro_pose:
        lb[k_cnt:k_cnt + 3] = -dr_lim
        ub[k_cnt:k_cnt + 3] = dr_lim
        lb[k_cnt + 3:k_cnt + 6] = -dt_lim
        ub[k_cnt + 3:k_cnt + 6] = dt_lim

    def _eval_state(x: np.ndarray, need_jac: bool):
        w = x[:k_cnt]
        P_loc_centered_cv = P0_centered + np.einsum("k,mkc->mc", w, D_base_cv)
        if solve_micro_pose:
            dr = x[k_cnt:k_cnt + 3]
            dt = x[k_cnt + 3:k_cnt + 6]
            R_nuis, dR_nuis = _rodrigues_and_jac(dr)
            P_rot = P_loc_centered_cv @ R_nuis.T
            P_cv = P_rot + (C_cv + dt).reshape(1, 3)
        else:
            R_nuis = None
            dR_nuis = None
            P_cv = P_loc_centered_cv + C_cv.reshape(1, 3)

        z = np.maximum(P_cv[:, 2], 1e-4)
        inv_z = 1.0 / z
        xn = P_cv[:, 0] * inv_z
        yn = P_cv[:, 1] * inv_z

        if has_dist:
            r2 = xn * xn + yn * yn
            rad = 1.0 + k1 * r2 + k2 * r2 * r2
            xd = xn * rad
            yd = yn * rad
        else:
            r2 = None
            rad = 1.0
            xd = xn
            yd = yn

        u_hat = fx * xd + cx
        v_hat = fy * yd + cy

        # Apply analytical Pseudo-Huber robust loss ONLY to 2D observation residuals;
        # keep all temporal/neutral/symmetry/pose regularizers strictly quadratic L2!
        r_obs = np.empty(2 * m_pts, dtype=np.float64)
        r_obs[0:2 * m_pts:2] = (u_hat - OBS_uv[:, 0]) * WT
        r_obs[1:2 * m_pts:2] = (v_hat - OBS_uv[:, 1]) * WT
        u_h = r_obs / huber_delta
        s_h = np.sqrt(1.0 + u_h * u_h)
        t_h = np.sqrt(2.0 * np.maximum(s_h - 1.0, 0.0))
        small_h = np.abs(u_h) < 1e-4
        phi_obs = np.where(small_h, r_obs, np.sign(r_obs) * huber_delta * t_h)

        res = np.empty(n_res, dtype=np.float64)
        res[0:2 * m_pts] = phi_obs
        off = 2 * m_pts
        res[off:off + k_cnt] = (w - w_prev) * sm_vec
        off += k_cnt
        res[off:off + k_cnt] = (w - w_neutral) * nu_vec
        off += k_cnt
        for idx_s, (iL, iR, w_sym) in enumerate(sym_pairs_eff):
            res[off + idx_s] = (w[iL] - w[iR]) * w_sym
        off += n_sym
        if solve_micro_pose:
            res[off:off + 3] = x[k_cnt:k_cnt + 3] * rot_prior_vec
            res[off + 3:off + 6] = x[k_cnt + 3:k_cnt + 6] * trans_prior_vec

        if not need_jac:
            return res, None

        # Analytical Jacobian (n_res, n_vars)
        J = np.zeros((n_res, n_vars), dtype=np.float64)
        if has_dist:
            drad = 2.0 * k1 + 4.0 * k2 * r2
            dxd_dxn = rad + drad * xn * xn
            dxd_dyn = drad * xn * yn
            dyd_dxn = dxd_dyn
            dyd_dyn = rad + drad * yn * yn
            Ju_P = np.stack([
                fx * dxd_dxn * inv_z,
                fx * dxd_dyn * inv_z,
                fx * (-(dxd_dxn * xn + dxd_dyn * yn) * inv_z),
            ], axis=1)
            Jv_P = np.stack([
                fy * dyd_dxn * inv_z,
                fy * dyd_dyn * inv_z,
                fy * (-(dyd_dxn * xn + dyd_dyn * yn) * inv_z),
            ], axis=1)
        else:
            Ju_P = np.stack([fx * inv_z, np.zeros_like(z), -fx * xn * inv_z], axis=1)
            Jv_P = np.stack([np.zeros_like(z), fy * inv_z, -fy * yn * inv_z], axis=1)

        Ju_Pw = Ju_P * WT[:, None]
        Jv_Pw = Jv_P * WT[:, None]

        D_rot = np.einsum("mka,ba->mkb", D_base_cv, R_nuis) if R_nuis is not None else D_base_cv
        J[0:2 * m_pts:2, :k_cnt] = np.einsum("mc,mkc->mk", Ju_Pw, D_rot)
        J[1:2 * m_pts:2, :k_cnt] = np.einsum("mc,mkc->mk", Jv_Pw, D_rot)

        if solve_micro_pose and dR_nuis is not None:
            for a in range(3):
                dP_da = P_loc_centered_cv @ dR_nuis[a].T
                J[0:2 * m_pts:2, k_cnt + a] = np.sum(Ju_Pw * dP_da, axis=1)
                J[1:2 * m_pts:2, k_cnt + a] = np.sum(Jv_Pw * dP_da, axis=1)
            J[0:2 * m_pts:2, k_cnt + 3:k_cnt + 6] = Ju_Pw
            J[1:2 * m_pts:2, k_cnt + 3:k_cnt + 6] = Jv_Pw

        dphi_dr = np.where(small_h, 1.0, np.abs(u_h) / np.maximum(s_h * t_h, 1e-12))
        J[0:2 * m_pts, :] *= dphi_dr[:, None]

        off = 2 * m_pts
        idx_k = np.arange(k_cnt)
        J[off + idx_k, idx_k] = sm_vec
        off += k_cnt
        J[off + idx_k, idx_k] = nu_vec
        off += k_cnt
        for idx_s, (iL, iR, w_sym) in enumerate(sym_pairs_eff):
            J[off + idx_s, iL] = w_sym
            J[off + idx_s, iR] = -w_sym
        off += n_sym
        if solve_micro_pose:
            J[off + 0, k_cnt + 0] = rot_prior_vec[0]
            J[off + 1, k_cnt + 1] = rot_prior_vec[1]
            J[off + 2, k_cnt + 2] = rot_prior_vec[2]
            J[off + 3, k_cnt + 3] = trans_prior_vec[0]
            J[off + 4, k_cnt + 4] = trans_prior_vec[1]
            J[off + 5, k_cnt + 5] = trans_prior_vec[2]

        return res, J

    cache = {"x": None, "res": None, "jac": None}

    def _ensure(x: np.ndarray):
        if cache["x"] is None or not np.array_equal(x, cache["x"]):
            r, j = _eval_state(x, need_jac=True)
            cache["x"] = x.copy()
            cache["res"] = r
            cache["jac"] = j

    def fun(x: np.ndarray) -> np.ndarray:
        _ensure(x)
        return cache["res"]

    def jac(x: np.ndarray) -> np.ndarray:
        _ensure(x)
        return cache["jac"]

    sol = least_squares(
        fun,
        x0,
        jac=jac,
        bounds=(lb, ub),
        method="trf",
        loss="linear",
        max_nfev=25,
    )
    w_sol = np.clip(sol.x[:k_cnt], 0.0, 1.0)
    if solve_micro_pose:
        dr_sol = sol.x[k_cnt:k_cnt + 3].copy()
        dt_sol = sol.x[k_cnt + 3:k_cnt + 6].copy()
    else:
        dr_sol = np.zeros(3, dtype=np.float64)
        dt_sol = np.zeros(3, dtype=np.float64)
    return w_sol, dr_sol, dt_sol


def _apply_micro_pose_refinement(
    mesh: str,
    cam: str,
    R_base: np.ndarray,
    t_base: np.ndarray,
    dr: np.ndarray,
    dt: np.ndarray,
    p0_base_center_cv: np.ndarray,
    frame_num: int,
    state: "state_mod.GeoTrackerState",
    force_key_even_small: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply pose refinement `(dr, dt)` to non-pinned frames respecting locked_axes; return applied `(R, t)`."""
    if state.is_frame_pinned(frame_num):
        return R_base, t_base
    if not force_key_even_small and float(np.linalg.norm(dr)) < 1e-6 and float(np.linalg.norm(dt)) < 1e-6:
        return R_base, t_base
    R_nuis, _ = cv2.Rodrigues(dr.reshape(3, 1))
    R_new = R_nuis @ R_base
    c = p0_base_center_cv.reshape(3, 1)
    t_new = (R_nuis @ (t_base.reshape(3, 1) - c)) + c + dt.reshape(3, 1)

    target_node = state.active_target_node()
    if not target_node or not cmds.objExists(target_node):
        return R_base, t_base
    locked_vals = {
        ax: float(cmds.getAttr(f"{target_node}.{ax}"))
        for ax, is_lk in state.locked_axes.items()
        if is_lk
    }
    animated_node = camera_utils.apply_cv_pose(mesh, cam, R_new, t_new, track_mode=state.track_mode)
    for ax, val in locked_vals.items():
        cmds.setAttr(f"{animated_node}.{ax}", val)
    if state.auto_keyframe:
        cmds.setKeyframe(animated_node, attribute=list(state_mod.AXIS_NAMES), time=frame_num)
    if locked_vals:
        return camera_utils.get_object_to_cv_cam(mesh, cam)
    return R_new, t_new


def _effective_expr_excluded_faces(mesh_transform: str, excluded_faces: Optional[List[int]]) -> List[int]:
    """Keep custom/hair/single-region masks, but unmask eyes & mouth when full Auto Rigid Face is set."""
    if not excluded_faces:
        return []
    excl_set = set(int(f) for f in excluded_faces)
    eyes_f = set(get_face_mask_preset_faces(mesh_transform, "eyes"))
    mouth_f = set(get_face_mask_preset_faces(mesh_transform, "mouth_nose"))
    hair_f = set(get_face_mask_preset_faces(mesh_transform, "hair_forehead"))
    if (
        eyes_f and mouth_f and hair_f
        and len(excl_set & eyes_f) >= 0.85 * len(eyes_f)
        and len(excl_set & mouth_f) >= 0.85 * len(mouth_f)
        and len(excl_set & hair_f) >= 0.85 * len(hair_f)
    ):
        expr_excl = excl_set - (eyes_f | mouth_f)
        return sorted(expr_excl)
    return list(excluded_faces)


def track_blendshapes_range(
    start_frame: int,
    end_frame: int,
    target_names: Optional[List[str]] = None,
    smoothness: float = 0.42,
    neutral_reg: float = 0.12,
    symmetry_coupling: bool = True,
    refine_rigid: bool = False,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[bool, str]:
    """Track facial BlendShape weights from `start_frame` to `end_frame` via Hybrid MP478 + Optical Flow."""
    from maya_geotracker import face_reshape

    state = state_mod.GeoTrackerState.instance()
    mesh = state.mesh_transform
    cam = state.camera_transform
    bs_node = state.blendshape_node

    if not mesh or not cmds.objExists(mesh) or not cam or not cmds.objExists(cam):
        return False, "Select a valid Target Mesh and Camera first."
    if not bs_node or not cmds.objExists(bs_node):
        found = find_blendshape_nodes(mesh)
        if not found:
            return False, "No BlendShape deformer found on Target Mesh. Create or attach one first."
        bs_node = found[0]
        state.blendshape_node = bs_node

    all_targets = get_blendshape_targets(bs_node)
    if target_names:
        active_targets = [t for t in target_names if t in all_targets]
    elif state.blendshape_targets:
        active_targets = [t for t in state.blendshape_targets if t in all_targets]
    else:
        active_targets = _default_active_targets(all_targets)

    if not active_targets:
        return False, "Select at least 1 BlendShape target to track."

    img_plane = tracker.get_camera_image_plane(cam)
    if not img_plane:
        return False, f"No Image Plane found on camera '{cam}'."

    step = 1 if end_frame >= start_frame else -1
    frames = list(range(start_frame, end_frame + step, step))
    if len(frames) < 2:
        return False, "Need at least 2 frames to track expressions."

    try:
        V0, deltas, active_vert_mask = extract_blendshape_deltas(mesh, bs_node, active_targets)
    except Exception as exc:
        return False, f"Failed to inspect BlendShape deltas: {exc}"

    if not np.any(active_vert_mask):
        return False, "Selected BlendShape targets produce zero vertex deformation."

    neutral_f = int(state.face_neutral_frame)
    w_neutral = np.array(
        [float(np.clip(cmds.getAttr(f"{bs_node}.{t}", time=neutral_f), 0.0, 1.0)) for t in active_targets],
        dtype=np.float64,
    )

    dist_coeffs = camera_utils.get_dist_coeffs(state.lens_k1, state.lens_k2)
    lr_pairs = _pair_lr_targets(active_targets)
    expr_excluded_faces = _effective_expr_excluded_faces(mesh, state.excluded_faces)
    lm_eval = _build_ict_landmark_evaluator(mesh, V0, deltas, expr_excluded_faces)

    def _get_occ_mask(f_num: int, img_w: int, img_h: int) -> Optional[np.ndarray]:
        if not state.mask_2d_path:
            return None
        return tracker.load_2d_occlusion_mask(
            state.mask_2d_path,
            f_num,
            img_w,
            img_h,
            invert=state.mask_2d_invert,
            strict_sequence=state.mask_2d_sequence_mode,
        )

    state.tracking_active = True
    state.cancel_tracking = False
    state.notify()

    tracked = 0
    total_steps = len(frames) - 1
    try:
        with tracker._suspend_viewport_refresh():
            neu_cal = _calibrate_neutral_static_offsets(
                lm_eval, mesh, cam, img_plane, neutral_f, w_neutral, dist_coeffs, _get_occ_mask
            )
            cmds.currentTime(start_frame, edit=True)
            w_prev = np.array(
                [float(np.clip(cmds.getAttr(f"{bs_node}.{t}"), 0.0, 1.0)) for t in active_targets],
                dtype=np.float64,
            )
            for t in active_targets:
                cmds.setKeyframe(bs_node, attribute=t, time=start_frame)

        gray_prev, _pyr, err_msg = tracker._get_frame_gray_and_pyramid(img_plane, frames[0])
        if gray_prev is None:
            return False, err_msg or f"Cannot read frame {frames[0]}."

        for i in range(total_steps):
            if state.cancel_tracking:
                return True, f"FaceTrack stopped at frame {frames[i]} ({tracked} frames tracked)."

            f_prev = frames[i]
            f_next = frames[i + 1]
            gray_next, _p2, err_msg = tracker._get_frame_gray_and_pyramid(img_plane, f_next)
            if gray_next is None:
                return False, f"Stopped: {err_msg}"

            img_h, img_w = gray_prev.shape[:2]
            occ_prev = _get_occ_mask(f_prev, img_w, img_h)
            occ_next = _get_occ_mask(f_next, img_w, img_h)

            with tracker._suspend_viewport_refresh():
                cmds.currentTime(f_prev, edit=True)
                K_prev = tracker.get_image_plate_intrinsics(cam, img_w, img_h)

                p0_loc, d_loc, img_pts_prev = _sample_deforming_features(
                    mesh, cam, gray_prev, K_prev, V0, deltas, active_vert_mask,
                    excluded_faces=expr_excluded_faces,
                    occ_mask_2d=occ_prev,
                    occlusion_meshes=state.occlusion_meshes,
                    dist_coeffs=dist_coeffs,
                )

                flow_p0 = None
                flow_d = None
                flow_obs = None

                if len(p0_loc) >= 6:
                    p0_cv = img_pts_prev.reshape(-1, 1, 2).astype(np.float32)
                    win_sz = (21, 21) if img_w >= 1200 else (17, 17)
                    lk_params = dict(
                        winSize=win_sz,
                        maxLevel=4,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, 0.005),
                    )
                    p1, st_f, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray_next, p0_cv, None, **lk_params)
                    p0_b, st_b, _ = (
                        cv2.calcOpticalFlowPyrLK(gray_next, gray_prev, p1, None, **lk_params)
                        if p1 is not None else (None, None, None)
                    )
                    if p1 is not None and p0_b is not None and st_f is not None and st_b is not None:
                        fb_err = np.linalg.norm((p0_cv - p0_b).reshape(-1, 2), axis=1)
                        good = (st_f.flatten() == 1) & (st_b.flatten() == 1) & (fb_err < 1.35)
                        if int(np.sum(good)) < 8:
                            good = (st_f.flatten() == 1) & (st_b.flatten() == 1) & (fb_err < 2.2)
                        if occ_next is not None:
                            pts_n = p1.reshape(-1, 2)
                            for idx_p in range(len(good)):
                                if not good[idx_p]:
                                    continue
                                ux = int(round(pts_n[idx_p, 0]))
                                vy = int(round(pts_n[idx_p, 1]))
                                if 0 <= ux < img_w and 0 <= vy < img_h and occ_next[vy, ux] > 0:
                                    good[idx_p] = False
                        if int(np.sum(good)) >= 6:
                            flow_p0 = p0_loc[good]
                            flow_d = d_loc[good]
                            flow_obs = p1.reshape(-1, 2)[good].astype(np.float64)

                cmds.currentTime(f_next, edit=True)
                K_next = tracker.get_image_plate_intrinsics(cam, img_w, img_h)
                R_next, t_next = camera_utils.get_object_to_cv_cam(mesh, cam)

                lm_p0 = None
                lm_d = None
                lm_obs = None
                lm_weights = None
                yaw_deg = 0.0
                if lm_eval is not None:
                    img_path_next = tracker.resolve_image_path_for_frame(img_plane, f_next)
                    bgr_next = cv2.imread(img_path_next, cv2.IMREAD_COLOR) if img_path_next else None
                    if bgr_next is not None:
                        target_be = str(lm_eval.get("backend", "MP478"))
                        det_next = face_reshape.detect_dense_landmarks_with_crop(bgr_next, preferred_backend=target_be)
                        if det_next is not None and det_next[4] == target_be:
                            pts_img_next = det_next[1]
                            bh_n, bw_n = bgr_next.shape[:2]
                            sc_xy = np.array([float(img_w) / float(max(1, bw_n)), float(img_h) / float(max(1, bh_n))], dtype=np.float64)
                            obs_lm_raw = pts_img_next[lm_eval["mp_indices"]] * sc_xy
                            lm_w_vis, _proj_prev, yaw_deg = _compute_lm_vis_weights(
                                lm_eval, R_next, t_next, K_next, dist_coeffs, w_prev, occ_next, img_w, img_h
                            )
                            if target_be == "GLR729" and det_next[2] is not None:
                                in_b_glr = (
                                    (obs_lm_raw[:, 0] >= 2.0) & (obs_lm_raw[:, 0] <= float(img_w) - 2.0)
                                    & (obs_lm_raw[:, 1] >= 2.0) & (obs_lm_raw[:, 1] <= float(img_h) - 2.0)
                                )
                                sig_n = np.asarray(det_next[2], dtype=np.float64)[lm_eval["mp_indices"]] * float(max(sc_xy[0], sc_xy[1]))
                                lm_w_vis = np.where(in_b_glr, lm_w_vis / (1.0 + (sig_n / 6.0) ** 2), 0.0)
                            if neu_cal is not None:
                                face_px_sc = max(40.0, float(max(obs_lm_raw[:, 0].ptp(), obs_lm_raw[:, 1].ptp())))
                                yaw_diff = abs(yaw_deg - float(neu_cal["yaw_deg"]))
                                yaw_fade = max(0.0, 1.0 - max(0.0, yaw_diff - 12.0) / 25.0)
                                obs_lm_adj = obs_lm_raw - (neu_cal["offset_norm"] * face_px_sc * yaw_fade)
                            else:
                                obs_lm_adj = obs_lm_raw
                            lm_p0 = lm_eval["p0_lm"]
                            lm_d = lm_eval["d_lm"]
                            lm_obs = obs_lm_adj
                            lm_weights = lm_w_vis

                has_mp = lm_obs is not None
                flow_w = 0.35 if has_mp else 1.0

                w_new, dr_sol, dt_sol = _solve_hybrid_expression_step(
                    K_next=K_next,
                    R_next=R_next,
                    t_next=t_next,
                    dist_coeffs=dist_coeffs,
                    w_prev=w_prev,
                    w_neutral=w_neutral,
                    smooth_reg=smoothness,
                    neutral_reg=neutral_reg,
                    lr_pairs=lr_pairs,
                    symmetry_coupling=symmetry_coupling,
                    solve_micro_pose=True,
                    flow_p0=flow_p0,
                    flow_d=flow_d,
                    flow_obs=flow_obs,
                    flow_weight=flow_w,
                    lm_p0=lm_p0,
                    lm_d=lm_d,
                    lm_obs=lm_obs,
                    lm_weights=lm_weights,
                    yaw_deg=yaw_deg,
                )

                if refine_rigid:
                    ref_pts = lm_p0 if lm_p0 is not None else flow_p0
                    if ref_pts is not None and len(ref_pts) > 0:
                        c_cv = np.mean((ref_pts @ R_next.T) + t_next.reshape(1, 3), axis=0)
                        _apply_micro_pose_refinement(
                            mesh, cam, R_next, t_next, dr_sol, dt_sol, c_cv, f_next, state
                        )

                for idx_t, t_name in enumerate(active_targets):
                    plug = f"{bs_node}.{t_name}"
                    val = float(w_new[idx_t])
                    if not cmds.getAttr(plug, lock=True):
                        cmds.setAttr(plug, val)
                        cmds.setKeyframe(bs_node, attribute=t_name, time=f_next, value=val)

            w_prev = w_new
            tracked += 1
            gray_prev = gray_next
            mode_tag = "MP478+OF" if has_mp else "OF"
            n_obs = (len(lm_obs) if lm_obs is not None else 0) + (len(flow_obs) if flow_obs is not None else 0)
            msg = f"FaceTrack [{mode_tag}] F{f_prev}->{f_next} ({n_obs} obs, {len(active_targets)} shapes)"
            state.last_status = msg
            if progress_cb:
                progress_cb(i + 1, total_steps, msg)

            try:
                omui2.M3dView.active3dView().refresh(False, True)
            except Exception:
                pass
    finally:
        state.tracking_active = False
        state.cancel_tracking = False
        state.notify()

    if tracked >= 5 and smoothness >= 0.30 and not state.cancel_tracking:
        with tracker._suspend_viewport_refresh():
            f_lo, f_hi = min(start_frame, end_frame), max(start_frame, end_frame)
            w_start_map = {t: float(cmds.getAttr(f"{bs_node}.{t}", time=start_frame)) for t in active_targets}
            smooth_blendshapes(bs_node, active_targets, f_lo, f_hi, window=5)
            for t, v_s in w_start_map.items():
                if not cmds.getAttr(f"{bs_node}.{t}", lock=True):
                    cmds.setKeyframe(bs_node, attribute=t, time=start_frame, value=v_s)
            if f_lo <= neutral_f <= f_hi:
                for idx_t, t in enumerate(active_targets):
                    if not cmds.getAttr(f"{bs_node}.{t}", lock=True):
                        cmds.setKeyframe(bs_node, attribute=t, time=neutral_f, value=float(w_neutral[idx_t]))

    return True, f"Tracked facial expressions across {tracked} frame(s) ({start_frame} -> {end_frame})."


def track_face_joint_range(
    start_frame: int,
    end_frame: int,
    target_names: Optional[List[str]] = None,
    smoothness: float = 0.42,
    neutral_reg: float = 0.12,
    symmetry_coupling: bool = True,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[bool, str]:
    """Zero-slip Joint 6-DoF Rigid + 53-FACS Expression tracker for ICT-FaceKit meshes."""
    from maya_geotracker import face_reshape

    state = state_mod.GeoTrackerState.instance()
    mesh = state.mesh_transform
    cam = state.camera_transform
    bs_node = state.blendshape_node

    if not mesh or not cmds.objExists(mesh) or not cam or not cmds.objExists(cam):
        return False, "Select a valid Target Mesh and Camera first."
    if not face_reshape.is_reshapable_mesh(mesh):
        return False, "Joint Face Track requires 'Head (VFX Clean)' or 'Face Mask (VFX Front)'."

    if not bs_node or not cmds.objExists(bs_node):
        found = find_blendshape_nodes(mesh)
        if not found:
            return False, "No BlendShape deformer found on Target Mesh. Create or attach one first."
        bs_node = found[0]
        state.blendshape_node = bs_node

    all_targets = get_blendshape_targets(bs_node)
    if target_names:
        active_targets = [t for t in target_names if t in all_targets]
    elif state.blendshape_targets:
        active_targets = [t for t in state.blendshape_targets if t in all_targets]
    else:
        active_targets = _default_active_targets(all_targets)

    if not active_targets:
        return False, "Select at least 1 BlendShape target to track."

    img_plane = tracker.get_camera_image_plane(cam)
    if not img_plane:
        return False, f"No Image Plane found on camera '{cam}'."

    step = 1 if end_frame >= start_frame else -1
    frames = list(range(start_frame, end_frame + step, step))
    if len(frames) < 2:
        return False, "Need at least 2 frames to track."

    try:
        V0, deltas, active_vert_mask = extract_blendshape_deltas(mesh, bs_node, active_targets)
    except Exception as exc:
        return False, f"Failed to inspect BlendShape deltas: {exc}"

    if not np.any(active_vert_mask):
        return False, "Selected BlendShape targets produce zero vertex deformation."

    neutral_f = int(state.face_neutral_frame)
    w_neutral = np.array(
        [float(np.clip(cmds.getAttr(f"{bs_node}.{t}", time=neutral_f), 0.0, 1.0)) for t in active_targets],
        dtype=np.float64,
    )

    dist_coeffs = camera_utils.get_dist_coeffs(state.lens_k1, state.lens_k2)
    lr_pairs = _pair_lr_targets(active_targets)
    expr_excluded_faces = _effective_expr_excluded_faces(mesh, state.excluded_faces)
    lm_eval = _build_ict_landmark_evaluator(mesh, V0, deltas, expr_excluded_faces, rigid_boost=2.0)
    if lm_eval is None:
        return False, "Missing MediaPipe dense landmark mapping on this mesh."

    def _get_occ_mask(f_num: int, img_w: int, img_h: int) -> Optional[np.ndarray]:
        if not state.mask_2d_path:
            return None
        return tracker.load_2d_occlusion_mask(
            state.mask_2d_path,
            f_num,
            img_w,
            img_h,
            invert=state.mask_2d_invert,
            strict_sequence=state.mask_2d_sequence_mode,
        )

    state.tracking_active = True
    state.cancel_tracking = False
    state.notify()

    tracked = 0
    total_steps = len(frames) - 1
    try:
        with tracker._suspend_viewport_refresh():
            neu_cal = _calibrate_neutral_static_offsets(
                lm_eval, mesh, cam, img_plane, neutral_f, w_neutral, dist_coeffs, _get_occ_mask
            )
            cmds.currentTime(start_frame, edit=True)
            target_node = state.active_target_node()
            if target_node and cmds.objExists(target_node):
                cmds.setKeyframe(target_node, attribute=list(state_mod.AXIS_NAMES), time=start_frame)
            w_prev = np.array(
                [float(np.clip(cmds.getAttr(f"{bs_node}.{t}"), 0.0, 1.0)) for t in active_targets],
                dtype=np.float64,
            )
            for t in active_targets:
                cmds.setKeyframe(bs_node, attribute=t, time=start_frame)
            R_prev, t_prev = camera_utils.get_object_to_cv_cam(mesh, cam)

        gray_prev, _pyr, err_msg = tracker._get_frame_gray_and_pyramid(img_plane, frames[0])
        if gray_prev is None:
            return False, err_msg or f"Cannot read frame {frames[0]}."

        for i in range(total_steps):
            if state.cancel_tracking:
                return True, f"Joint FaceTrack stopped at frame {frames[i]} ({tracked} frames tracked)."

            f_prev = frames[i]
            f_next = frames[i + 1]
            gray_next, _p2, err_msg = tracker._get_frame_gray_and_pyramid(img_plane, f_next)
            if gray_next is None:
                return False, f"Stopped: {err_msg}"

            img_h, img_w = gray_prev.shape[:2]
            occ_prev = _get_occ_mask(f_prev, img_w, img_h)
            occ_next = _get_occ_mask(f_next, img_w, img_h)

            with tracker._suspend_viewport_refresh():
                cmds.currentTime(f_prev, edit=True)
                K_prev = tracker.get_image_plate_intrinsics(cam, img_w, img_h)

                p0_loc, d_loc, img_pts_prev = _sample_deforming_features(
                    mesh, cam, gray_prev, K_prev, V0, deltas, active_vert_mask,
                    excluded_faces=expr_excluded_faces,
                    occ_mask_2d=occ_prev,
                    occlusion_meshes=state.occlusion_meshes,
                    dist_coeffs=dist_coeffs,
                )

                flow_p0 = None
                flow_d = None
                flow_obs = None
                if len(p0_loc) >= 6:
                    p0_cv = img_pts_prev.reshape(-1, 1, 2).astype(np.float32)
                    win_sz = (21, 21) if img_w >= 1200 else (17, 17)
                    lk_params = dict(
                        winSize=win_sz,
                        maxLevel=4,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, 0.005),
                    )
                    p1, st_f, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray_next, p0_cv, None, **lk_params)
                    p0_b, st_b, _ = (
                        cv2.calcOpticalFlowPyrLK(gray_next, gray_prev, p1, None, **lk_params)
                        if p1 is not None else (None, None, None)
                    )
                    if p1 is not None and p0_b is not None and st_f is not None and st_b is not None:
                        fb_err = np.linalg.norm((p0_cv - p0_b).reshape(-1, 2), axis=1)
                        good = (st_f.flatten() == 1) & (st_b.flatten() == 1) & (fb_err < 1.35)
                        if int(np.sum(good)) < 8:
                            good = (st_f.flatten() == 1) & (st_b.flatten() == 1) & (fb_err < 2.2)
                        if occ_next is not None:
                            pts_n = p1.reshape(-1, 2)
                            for idx_p in range(len(good)):
                                if not good[idx_p]:
                                    continue
                                ux = int(round(pts_n[idx_p, 0]))
                                vy = int(round(pts_n[idx_p, 1]))
                                if 0 <= ux < img_w and 0 <= vy < img_h and occ_next[vy, ux] > 0:
                                    good[idx_p] = False
                        if int(np.sum(good)) >= 6:
                            flow_p0 = p0_loc[good]
                            flow_d = d_loc[good]
                            flow_obs = p1.reshape(-1, 2)[good].astype(np.float64)

                cmds.currentTime(f_next, edit=True)
                K_next = tracker.get_image_plate_intrinsics(cam, img_w, img_h)

                if state.is_frame_pinned(f_next):
                    R_base, t_base = camera_utils.get_object_to_cv_cam(mesh, cam)
                else:
                    R_base, t_base = R_prev, t_prev

                lm_p0 = None
                lm_d = None
                lm_obs = None
                lm_weights = None
                yaw_deg = 0.0
                img_path_next = tracker.resolve_image_path_for_frame(img_plane, f_next)
                bgr_next = cv2.imread(img_path_next, cv2.IMREAD_COLOR) if img_path_next else None
                if bgr_next is not None:
                    target_be = str(lm_eval.get("backend", "MP478"))
                    det_next = face_reshape.detect_dense_landmarks_with_crop(bgr_next, preferred_backend=target_be)
                    if det_next is not None and det_next[4] == target_be:
                        pts_img_next = det_next[1]
                        bh_n, bw_n = bgr_next.shape[:2]
                        sc_xy = np.array([float(img_w) / float(max(1, bw_n)), float(img_h) / float(max(1, bh_n))], dtype=np.float64)
                        obs_lm_raw = pts_img_next[lm_eval["mp_indices"]] * sc_xy
                        lm_w_vis, _proj_prev, yaw_deg = _compute_lm_vis_weights(
                            lm_eval, R_base, t_base, K_next, dist_coeffs, w_prev, occ_next, img_w, img_h
                        )
                        if target_be == "GLR729" and det_next[2] is not None:
                            in_b_glr = (
                                (obs_lm_raw[:, 0] >= 2.0) & (obs_lm_raw[:, 0] <= float(img_w) - 2.0)
                                & (obs_lm_raw[:, 1] >= 2.0) & (obs_lm_raw[:, 1] <= float(img_h) - 2.0)
                            )
                            sig_n = np.asarray(det_next[2], dtype=np.float64)[lm_eval["mp_indices"]] * float(max(sc_xy[0], sc_xy[1]))
                            lm_w_vis = np.where(in_b_glr, lm_w_vis / (1.0 + (sig_n / 6.0) ** 2), 0.0)
                        if neu_cal is not None:
                            face_px_sc = max(40.0, float(max(obs_lm_raw[:, 0].ptp(), obs_lm_raw[:, 1].ptp())))
                            yaw_diff = abs(yaw_deg - float(neu_cal["yaw_deg"]))
                            yaw_fade = max(0.0, 1.0 - max(0.0, yaw_diff - 12.0) / 25.0)
                            obs_lm_adj = obs_lm_raw - (neu_cal["offset_norm"] * face_px_sc * yaw_fade)
                        else:
                            obs_lm_adj = obs_lm_raw
                        lm_p0 = lm_eval["p0_lm"]
                        lm_d = lm_eval["d_lm"]
                        lm_obs = obs_lm_adj
                        lm_weights = lm_w_vis

                has_mp = lm_obs is not None
                flow_w = 0.25 if has_mp else 1.0

                w_new, dr_sol, dt_sol = _solve_hybrid_expression_step(
                    K_next=K_next,
                    R_next=R_base,
                    t_next=t_base,
                    dist_coeffs=dist_coeffs,
                    w_prev=w_prev,
                    w_neutral=w_neutral,
                    smooth_reg=smoothness,
                    neutral_reg=neutral_reg,
                    lr_pairs=lr_pairs,
                    symmetry_coupling=symmetry_coupling,
                    solve_micro_pose=True,
                    flow_p0=flow_p0,
                    flow_d=flow_d,
                    flow_obs=flow_obs,
                    flow_weight=flow_w,
                    lm_p0=lm_p0,
                    lm_d=lm_d,
                    lm_obs=lm_obs,
                    lm_weights=lm_weights,
                    yaw_deg=yaw_deg,
                    joint_pose_mode=True,
                )

                ref_pts = lm_p0 if lm_p0 is not None else flow_p0
                if ref_pts is not None and len(ref_pts) > 0:
                    c_cv = np.mean((ref_pts @ R_base.T) + t_base.reshape(1, 3), axis=0)
                    R_next_out, t_next_out = _apply_micro_pose_refinement(
                        mesh, cam, R_base, t_base, dr_sol, dt_sol, c_cv, f_next, state,
                        force_key_even_small=True,
                    )
                else:
                    R_next_out, t_next_out = R_base, t_base

                for idx_t, t_name in enumerate(active_targets):
                    plug = f"{bs_node}.{t_name}"
                    val = float(w_new[idx_t])
                    if not cmds.getAttr(plug, lock=True):
                        cmds.setAttr(plug, val)
                        cmds.setKeyframe(bs_node, attribute=t_name, time=f_next, value=val)

            R_prev, t_prev = R_next_out, t_next_out
            w_prev = w_new
            tracked += 1
            gray_prev = gray_next
            mode_tag = "Joint MP478+OF" if has_mp else "Joint OF"
            n_obs = (len(lm_obs) if lm_obs is not None else 0) + (len(flow_obs) if flow_obs is not None else 0)
            msg = f"[{mode_tag}] F{f_prev}->{f_next} ({n_obs} obs, {len(active_targets)} shapes)"
            state.last_status = msg
            if progress_cb:
                progress_cb(i + 1, total_steps, msg)

            try:
                omui2.M3dView.active3dView().refresh(False, True)
            except Exception:
                pass
    finally:
        state.tracking_active = False
        state.cancel_tracking = False
        state.notify()

    if tracked >= 5 and smoothness >= 0.30 and not state.cancel_tracking:
        with tracker._suspend_viewport_refresh():
            f_lo, f_hi = min(start_frame, end_frame), max(start_frame, end_frame)
            tgt_node = state.active_target_node()
            start_pose = (
                {a: float(cmds.getAttr(f"{tgt_node}.{a}", time=start_frame)) for a in state_mod.AXIS_NAMES}
                if tgt_node and cmds.objExists(tgt_node) else None
            )
            w_start_map = {t: float(cmds.getAttr(f"{bs_node}.{t}", time=start_frame)) for t in active_targets}
            if tgt_node and cmds.objExists(tgt_node):
                tracker.smooth_mesh_animation(tgt_node, f_lo, f_hi, window=5, preserve_pinned_frames=True)
            smooth_blendshapes(bs_node, active_targets, f_lo, f_hi, window=5)
            if start_pose and tgt_node and cmds.objExists(tgt_node):
                for a, v_p in start_pose.items():
                    cmds.setKeyframe(tgt_node, attribute=a, time=start_frame, value=v_p)
            for t, v_s in w_start_map.items():
                if not cmds.getAttr(f"{bs_node}.{t}", lock=True):
                    cmds.setKeyframe(bs_node, attribute=t, time=start_frame, value=v_s)
            if f_lo <= neutral_f <= f_hi:
                for idx_t, t in enumerate(active_targets):
                    if not cmds.getAttr(f"{bs_node}.{t}", lock=True):
                        cmds.setKeyframe(bs_node, attribute=t, time=neutral_f, value=float(w_neutral[idx_t]))

    return True, f"Joint-tracked Rigid Head + Expressions across {tracked} frame(s) ({start_frame} -> {end_frame})."


def smooth_blendshapes(
    bs_node: str,
    target_names: List[str],
    start_frame: int,
    end_frame: int,
    window: int = 5,
) -> Tuple[bool, str]:
    """Apply Savitzky-Golay temporal smoothing to BlendShape animation curves (clamped [0, 1])."""
    if not bs_node or not cmds.objExists(bs_node):
        return False, "No valid BlendShape node."
    if not target_names:
        return False, "No BlendShape targets selected."

    f0, f1 = min(int(start_frame), int(end_frame)), max(int(start_frame), int(end_frame))
    frames = list(range(f0, f1 + 1))
    n = len(frames)
    if n < 5:
        return False, "Need at least 5 frames to smooth expressions."

    win = int(window)
    if win % 2 == 0:
        win += 1
    win = max(3, min(win, n if n % 2 == 1 else n - 1))
    poly = min(2, win - 1)

    for t in target_names:
        plug = f"{bs_node}.{t}"
        if not cmds.objExists(plug) or cmds.getAttr(plug, lock=True):
            continue
        vals = np.array([float(cmds.getAttr(plug, time=f)) for f in frames], dtype=np.float64)
        smoothed = np.clip(savgol_filter(vals, window_length=win, polyorder=poly), 0.0, 1.0)
        for idx, f in enumerate(frames):
            cmds.setKeyframe(bs_node, attribute=t, time=f, value=float(smoothed[idx]))

    return True, f"Smoothed {len(target_names)} BlendShape curve(s) across F{f0}..{f1} (window={win})."


def reset_blendshapes(
    bs_node: str,
    target_names: List[str],
    delete_keys: bool = True,
) -> Tuple[bool, str]:
    """Reset selected BlendShape targets back to 0.0 (optionally clearing keyframes)."""
    if not bs_node or not cmds.objExists(bs_node):
        return False, "No valid BlendShape node."
    if not target_names:
        return False, "No BlendShape targets selected."

    for t in target_names:
        plug = f"{bs_node}.{t}"
        if not cmds.objExists(plug):
            continue
        if delete_keys:
            try:
                cmds.cutKey(bs_node, attribute=t, clear=True)
            except Exception:
                pass
        if not cmds.getAttr(plug, lock=True):
            cmds.setAttr(plug, 0.0)

    return True, f"Reset {len(target_names)} BlendShape target(s) to 0.0."
