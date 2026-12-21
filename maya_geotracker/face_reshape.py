"""KeenTools FaceBuilder-grade 3DMM + Symmetric Elastic Reshape Solver for Maya GeoTracker.

Architecture:
1. Dense 256x256 Neural Landmark Detector: Google MediaPipe Face Landmarker V2 ONNX (478 pts)
   with upright eye-level affine cropping and PFLD 68-landmark fallback.
2. Stage 1 — Eigenvalue-weighted Symmetric 3DMM PCA + Optional Joint Focal Length + Clean
   Identity/Expression Separation (heavy prior prevents expression leakage on neutral faces).
3. Stage 2 — Dynamic Sliding Occluding Contour re-binding for 3/4 and profile angles.
4. Stage 3 — Symmetric Multi-View Local Elastic Gaussian-RBF Surface Deformation so pins and
   landmarks hug individual cheekbones, nose bridges, jaws, and eyelids without twisting anatomy.
"""

import json
import math
import os
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

import maya.cmds as cmds
import maya.api.OpenMaya as om2
import maya.api.OpenMayaUI as omui2

import maya_geotracker.state as state_mod
from maya_geotracker import camera_utils, mesh_presets, tracker


# Caches
_IDENTITY_ARCHIVE_CACHE: Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = None
_FACS_ARCHIVE_CACHE: Optional[Tuple[List[str], np.ndarray]] = None
_MP468_ARCHIVE_CACHE: Optional[Dict[str, np.ndarray]] = None
_PFLD_NET_CACHE = None
_MP478_SESSION_CACHE = None
_SYM_MAP_CACHE: Dict[Tuple[int, str], np.ndarray] = {}

# Official WFLW 98-point -> Multi-PIE / iBUG 68-point mapping (PFLD fallback)
_WFLW_98_TO_IBUG_68 = [
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
    33, 34, 35, 36, 37, 42, 43, 44, 45, 46,
    51, 52, 53, 54, 55, 56, 57, 58, 59,
    60, 61, 63, 64, 65, 67, 68, 69, 71, 72, 73, 75,
    76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87,
    88, 89, 90, 91, 92, 93, 94, 95,
]


# ---------------------------------------------------------------------------
# Archive & Topology Helpers
# ---------------------------------------------------------------------------

def _get_identity_archive() -> Tuple[np.ndarray, np.ndarray]:
    global _IDENTITY_ARCHIVE_CACHE
    if _IDENTITY_ARCHIVE_CACHE is not None:
        return _IDENTITY_ARCHIVE_CACHE[0], _IDENTITY_ARCHIVE_CACHE[1]
    npz_path = mesh_presets.ICT_IDENTITY_NPZ
    if not os.path.isfile(npz_path):
        raise RuntimeError(f"Missing identity basis file: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as data:
        neutral = np.asarray(data["neutral_verts"], dtype=np.float64)
        deltas = np.asarray(data["deltas"], dtype=np.float64)
        lm68 = np.asarray(data["lm68_vert_ids"], dtype=np.int32) if "lm68_vert_ids" in data else None
    _IDENTITY_ARCHIVE_CACHE = (neutral, deltas, lm68)
    return neutral, deltas


def _get_lm68_ids_full() -> Optional[np.ndarray]:
    _get_identity_archive()
    return _IDENTITY_ARCHIVE_CACHE[2] if _IDENTITY_ARCHIVE_CACHE is not None else None


def _get_mp468_archive() -> Optional[Dict[str, np.ndarray]]:
    global _MP468_ARCHIVE_CACHE
    if _MP468_ARCHIVE_CACHE is not None:
        return _MP468_ARCHIVE_CACHE
    npz_path = mesh_presets.ICT_MP468_MAP_NPZ
    if not os.path.isfile(npz_path):
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            _MP468_ARCHIVE_CACHE = {k: np.asarray(data[k]) for k in data.files}
        return _MP468_ARCHIVE_CACHE
    except Exception:
        return None


def _find_editable_mesh_shape(mesh_transform: str) -> str:
    """Return the upstream Orig shape if a deformer (like blendShape) is active, else main mesh shape."""
    shapes = cmds.listRelatives(mesh_transform, shapes=True, type="mesh", fullPath=True) or []
    if not shapes:
        raise RuntimeError(f"No mesh shape found on '{mesh_transform}'.")
    for s in shapes:
        if cmds.getAttr(f"{s}.intermediateObject"):
            if cmds.listConnections(s, source=False, destination=True):
                return s
    for s in shapes:
        if not cmds.getAttr(f"{s}.intermediateObject"):
            return s
    return shapes[0]


def _get_mesh_vertex_count(mesh_transform: str) -> int:
    shape = _find_editable_mesh_shape(mesh_transform)
    dag = camera_utils.get_dag_path(shape)
    return int(om2.MFnMesh(dag).numVertices)


def _get_source_vert_map(mesh_transform: str, n_v: int, n_full: int) -> Optional[List[int]]:
    if cmds.attributeQuery(mesh_presets.SOURCE_VERT_MAP_ATTR, node=mesh_transform, exists=True):
        try:
            raw = cmds.getAttr(f"{mesh_transform}.{mesh_presets.SOURCE_VERT_MAP_ATTR}") or ""
            vmap = json.loads(raw)
            if isinstance(vmap, list) and len(vmap) == n_v and max(vmap) < n_full:
                return [int(v) for v in vmap]
        except Exception:
            pass
    return None


def get_head_model_type(mesh_transform: str) -> str:
    """Return `'gnm'` for Google GNM OpenXR Head, `'ict'` for ICT-FaceKit Head/Mask, else `''`."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return ""
    from maya_geotracker import gnm_model
    if gnm_model.is_gnm_mesh(mesh_transform):
        return "gnm"
    if not os.path.isfile(mesh_presets.ICT_IDENTITY_NPZ):
        return ""
    try:
        neutral, _deltas = _get_identity_archive()
        n_v = _get_mesh_vertex_count(mesh_transform)
    except Exception:
        return ""

    if _get_source_vert_map(mesh_transform, n_v, len(neutral)) is not None:
        return "ict"

    preset_id = ""
    if cmds.attributeQuery(mesh_presets.PRESET_ID_ATTR, node=mesh_transform, exists=True):
        preset_id = str(cmds.getAttr(f"{mesh_transform}.{mesh_presets.PRESET_ID_ATTR}") or "")
    if (preset_id == "ict_vfx_head" or n_v == len(neutral)) and n_v == len(neutral):
        return "ict"
    return ""


def is_reshapable_mesh(mesh_transform: str) -> bool:
    """Return True if `mesh_transform` matches Google GNM Head or ICT-FaceKit Head/Face Mask."""
    return bool(get_head_model_type(mesh_transform))


def load_identity_basis(mesh_transform: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (V_neutral (N, 3), basis (K, N, 3)) matching `mesh_transform`'s local vertex space."""
    if get_head_model_type(mesh_transform) == "gnm":
        from maya_geotracker import gnm_model
        return gnm_model.load_gnm_identity_basis(head_only=True, mesh_transform=mesh_transform)
    neutral_full, deltas_full = _get_identity_archive()
    n_v = _get_mesh_vertex_count(mesh_transform)
    vmap = _get_source_vert_map(mesh_transform, n_v, len(neutral_full))

    if vmap is not None:
        sub_neutral = neutral_full[vmap].copy()
        bmin = sub_neutral.min(axis=0)
        bmax = sub_neutral.max(axis=0)
        sub_neutral -= 0.5 * (bmin + bmax)
        sub_deltas = deltas_full[:, vmap, :].copy()
        return sub_neutral, sub_deltas

    if n_v != len(neutral_full):
        raise RuntimeError(
            f"Mesh '{mesh_transform}' ({n_v} verts) does not match ICT-FaceKit topology ({len(neutral_full)} verts)."
        )
    return neutral_full.copy(), deltas_full.copy()


def get_symmetry_vert_map(mesh_transform: str) -> np.ndarray:
    """Return `(N_v,)` left-right mirror vertex index array in `mesh_transform`'s vertex layout."""
    if get_head_model_type(mesh_transform) == "gnm":
        from maya_geotracker import gnm_model
        return gnm_model.get_gnm_mirror_map(mesh_transform=mesh_transform)
    neutral_full, _deltas_full = _get_identity_archive()
    n_v = _get_mesh_vertex_count(mesh_transform)
    vmap = _get_source_vert_map(mesh_transform, n_v, len(neutral_full))
    cache_key = (n_v, "sub" if vmap is not None else "full")
    cached = _SYM_MAP_CACHE.get(cache_key)
    if cached is not None and len(cached) == n_v:
        return cached

    arch = _get_mp468_archive()
    if arch is not None and "sym_vert_map" in arch and len(arch["sym_vert_map"]) == len(neutral_full):
        sym_full = np.asarray(arch["sym_vert_map"], dtype=np.int32)
    else:
        v_mir = neutral_full.copy()
        v_mir[:, 0] = -v_mir[:, 0]
        _d, idxs = cKDTree(neutral_full).query(v_mir)
        sym_full = np.asarray(idxs, dtype=np.int32)

    if vmap is not None:
        orig_to_sub = {ov: i for i, ov in enumerate(vmap)}
        sym_sub = np.array([orig_to_sub.get(int(sym_full[ov]), i) for i, ov in enumerate(vmap)], dtype=np.int32)
        _SYM_MAP_CACHE[cache_key] = sym_sub
        return sym_sub

    _SYM_MAP_CACHE[cache_key] = sym_full
    return sym_full


def _get_facs_archive() -> Optional[Tuple[List[str], np.ndarray]]:
    global _FACS_ARCHIVE_CACHE
    if _FACS_ARCHIVE_CACHE is not None:
        return _FACS_ARCHIVE_CACHE
    npz_path = mesh_presets.ICT_FACS_NPZ
    if not os.path.isfile(npz_path):
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            t_names = [str(n) for n in data["target_names"].tolist()]
            deltas = np.asarray(data["deltas"], dtype=np.float64)
        _FACS_ARCHIVE_CACHE = (t_names, deltas)
        return _FACS_ARCHIVE_CACHE
    except Exception:
        return None


_CORE_RESHAPE_EXPRS = frozenset({
    "jawOpen",
    "mouthSmile_L", "mouthSmile_R",
    "mouthFrown_L", "mouthFrown_R",
    "mouthFunnel", "mouthPucker",
    "mouthUpperUp_L", "mouthUpperUp_R",
    "noseSneer_L", "noseSneer_R",
    "browInnerUp_L", "browInnerUp_R", "browInnerUp",
    "browDown_L", "browDown_R",
    "browOuterUp_L", "browOuterUp_R",
    "eyeBlink_L", "eyeBlink_R",
    "eyeSquint_L", "eyeSquint_R",
    "cheekSquint_L", "cheekSquint_R",
})


def load_expression_basis(
    mesh_transform: str, core_only: bool = True
) -> Optional[Tuple[List[str], np.ndarray]]:
    """Return (target_names, exp_deltas (E, N, 3)) matching `mesh_transform`'s vertex layout."""
    if get_head_model_type(mesh_transform) == "gnm":
        from maya_geotracker import gnm_model
        return gnm_model.load_gnm_expression_basis(core_only=core_only, mesh_transform=mesh_transform)
    arch = _get_facs_archive()
    if arch is None:
        return None
    t_names, deltas_full = arch
    n_v = _get_mesh_vertex_count(mesh_transform)
    vmap = _get_source_vert_map(mesh_transform, n_v, deltas_full.shape[1])

    if vmap is not None:
        sel_names = list(t_names)
        sel_deltas = deltas_full[:, vmap, :].copy()
    elif n_v == deltas_full.shape[1]:
        sel_names = list(t_names)
        sel_deltas = deltas_full.copy()
    else:
        return None

    if core_only and len(sel_names) > len(_CORE_RESHAPE_EXPRS):
        keep = [i for i, n in enumerate(sel_names) if n in _CORE_RESHAPE_EXPRS]
        if len(keep) >= 8:
            sel_names = [sel_names[i] for i in keep]
            sel_deltas = sel_deltas[keep]
    return sel_names, sel_deltas


def _ensure_blendshape_node(mesh_transform: str) -> Optional[str]:
    """Return active BlendShape node on `mesh_transform` or attach the 17 FACS targets."""
    from maya_geotracker import face_tracker

    state = state_mod.GeoTrackerState.instance()
    existing = face_tracker.find_blendshape_nodes(mesh_transform)
    if existing:
        bs = existing[0]
        state.blendshape_node = bs
        if not state.blendshape_targets:
            state.blendshape_targets = face_tracker.get_blendshape_targets(bs)
        return bs

    ok, _msg, tgts = face_tracker.create_auto_face_blendshapes(mesh_transform)
    if ok and state.blendshape_node and cmds.objExists(state.blendshape_node):
        state.blendshape_targets = list(tgts)
        return state.blendshape_node
    return None


def _read_frame_expression_weights(bs_node: Optional[str], target_names: List[str], frame: int) -> np.ndarray:
    w = np.zeros(len(target_names), dtype=np.float64)
    if not bs_node or not cmds.objExists(bs_node):
        return w
    for i, t_name in enumerate(target_names):
        plug = f"{bs_node}.{t_name}"
        if cmds.objExists(plug):
            try:
                w[i] = float(np.clip(cmds.getAttr(plug, time=frame), 0.0, 1.0))
            except Exception:
                pass
    return w


def _apply_frame_expression_weights(
    bs_node: Optional[str],
    target_names: List[str],
    weights: np.ndarray,
    frame: int,
    keyframe: bool,
) -> None:
    if not bs_node or not cmds.objExists(bs_node):
        return
    for i, t_name in enumerate(target_names):
        plug = f"{bs_node}.{t_name}"
        if not cmds.objExists(plug):
            continue
        try:
            if not cmds.getAttr(plug, lock=True):
                val = float(np.clip(weights[i], 0.0, 1.0))
                cmds.setAttr(plug, val)
                if keyframe:
                    cmds.setKeyframe(bs_node, attribute=t_name, time=frame, value=val)
        except Exception:
            pass


def _format_top_expressions(
    target_names: List[str], weights: np.ndarray, threshold: float = 0.08, max_items: int = 3
) -> str:
    pairs = [
        (float(weights[i]), target_names[i])
        for i in range(min(len(target_names), len(weights)))
        if float(weights[i]) >= threshold
    ]
    pairs.sort(key=lambda item: item[0], reverse=True)
    if not pairs:
        return ""
    return ", ".join(f"{name}={val:.2f}" for val, name in pairs[:max_items])


# ---------------------------------------------------------------------------
# Pin Surface Binding & Combined (PCA + Symmetric RBF Elastic) Mesh Apply
# ---------------------------------------------------------------------------

def _closest_point_barycentric_on_triangle(
    pt: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> Tuple[float, Tuple[float, float, float]]:
    """Return (squared_distance, (b0, b1, b2)) clamped to triangle ABC."""
    ab = b - a
    ac = c - a
    ap = pt - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.sum((pt - a) ** 2)), (1.0, 0.0, 0.0)

    bp = pt - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return float(np.sum((pt - b) ** 2)), (0.0, 1.0, 0.0)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / max(1e-12, d1 - d3)
        proj = a + v * ab
        return float(np.sum((pt - proj) ** 2)), (1.0 - v, v, 0.0)

    cp = pt - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return float(np.sum((pt - c) ** 2)), (0.0, 0.0, 1.0)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / max(1e-12, d2 - d6)
        proj = a + w * ac
        return float(np.sum((pt - proj) ** 2)), (1.0 - w, 0.0, w)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / max(1e-12, (d4 - d3) + (d5 - d6))
        proj = b + w * (c - b)
        return float(np.sum((pt - proj) ** 2)), (0.0, 1.0 - w, w)

    denom = 1.0 / max(1e-12, va + vb + vc)
    v = vb * denom
    w = vc * denom
    u = 1.0 - v - w
    proj = u * a + v * b + w * c
    return float(np.sum((pt - proj) ** 2)), (float(u), float(v), float(w))


def bind_pins_to_surface(mesh_transform: str, pins: List["state_mod.Pin"]) -> None:
    """Bind any unbound Pins to exact surface triangle vertices & barycentric weights."""
    if not pins:
        return
    unbound = [p for p in pins if p.tri_verts is None or p.tri_bary is None]
    if not unbound:
        return

    dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(dag)
    verts_np = np.asarray(fn_mesh.getPoints(om2.MSpace.kObject), dtype=np.float64)[:, :3]

    for pin in unbound:
        mp = om2.MPoint(pin.local_pos[0], pin.local_pos[1], pin.local_pos[2])
        closest_pt, poly_id = fn_mesh.getClosestPoint(mp, om2.MSpace.kObject)
        pt_np = np.array([closest_pt.x, closest_pt.y, closest_pt.z], dtype=np.float64)

        poly_verts = list(fn_mesh.getPolygonVertices(poly_id))
        n_tris = max(1, len(poly_verts) - 2)
        best_d2 = float("inf")
        best_tri = (poly_verts[0], poly_verts[1], poly_verts[2])
        best_bary = (1.0, 0.0, 0.0)

        for t_idx in range(n_tris):
            v0, v1, v2 = fn_mesh.getPolygonTriangleVertices(poly_id, t_idx)
            d2, bary = _closest_point_barycentric_on_triangle(
                pt_np, verts_np[v0], verts_np[v1], verts_np[v2]
            )
            if d2 < best_d2:
                best_d2 = d2
                best_tri = (int(v0), int(v1), int(v2))
                best_bary = bary

        pin.tri_verts = best_tri
        pin.tri_bary = best_bary


def sync_pins_to_evaluated_mesh(mesh_transform: str) -> None:
    """Refresh Pin `local_pos` to match current evaluated (Identity + Elastic + BlendShape) vertices."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return
    try:
        dag = camera_utils.get_mesh_shape_dag(mesh_transform)
        fn_eval = om2.MFnMesh(dag)
        V_eval = np.asarray(fn_eval.getPoints(om2.MSpace.kObject), dtype=np.float64)[:, :3]
    except Exception:
        return

    n_verts = len(V_eval)
    if n_verts == 0:
        return
    state = state_mod.GeoTrackerState.instance()
    for pin in state.pins:
        if pin.tri_verts is not None and pin.tri_bary is not None:
            v0, v1, v2 = pin.tri_verts
            b0, b1, b2 = pin.tri_bary
            if 0 <= v0 < n_verts and 0 <= v1 < n_verts and 0 <= v2 < n_verts:
                p_new = b0 * V_eval[v0] + b1 * V_eval[v1] + b2 * V_eval[v2]
                pin.local_pos = (float(p_new[0]), float(p_new[1]), float(p_new[2]))


def eval_local_rbf_deltas(
    points_neutral: np.ndarray,
    handles: Optional[List[dict]],
    max_disp: Optional[float] = None,
) -> np.ndarray:
    """Evaluate smooth Gaussian RBF elastic deformation at `points_neutral (N, 3)`."""
    if not handles or len(points_neutral) == 0:
        return np.zeros((len(points_neutral), 3), dtype=np.float64)

    centers = np.array([h["pos"] for h in handles], dtype=np.float64)
    weights = np.array([h["w"] for h in handles], dtype=np.float64)
    sigmas = np.maximum(1e-3, np.array([float(h.get("sigma", 1.8)) for h in handles], dtype=np.float64))

    diff = points_neutral[:, None, :] - centers[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    phi = np.exp(-0.5 * dist2 / (sigmas[None, :] ** 2))
    delta = phi @ weights

    if max_disp is not None and max_disp > 0.0:
        norms = np.linalg.norm(delta, axis=1)
        over = norms > float(max_disp)
        if np.any(over):
            delta[over] *= (float(max_disp) / norms[over])[:, None]
    return delta


def _get_face_height(mesh_transform: str, V_neutral: np.ndarray) -> float:
    """Return anatomical face Y-span (cm) — GNM uses `hockey_mask` (~17.8 cm) instead of full head+shoulders (~34 cm)."""
    if get_head_model_type(mesh_transform) == "gnm":
        from maya_geotracker import gnm_model
        return gnm_model.get_gnm_face_height()
    return max(1.0, float(V_neutral[:, 1].max() - V_neutral[:, 1].min()))


def apply_face_shape(
    mesh_transform: str,
    coeffs: Optional[List[float]],
    local_handles: Optional[List[dict]] = None,
    lock_symmetry: bool = True,
    update_pins: bool = True,
) -> bool:
    """Apply combined 3DMM PCA `coeffs` + symmetric Gaussian RBF `local_handles` onto mesh (deformer-safe)."""
    if not is_reshapable_mesh(mesh_transform):
        return False
    V_neutral, basis = load_identity_basis(mesh_transform)
    k_cnt = basis.shape[0]

    beta = np.zeros(k_cnt, dtype=np.float64)
    if coeffs is not None and len(coeffs) > 0:
        n_copy = min(k_cnt, len(coeffs))
        beta[:n_copy] = np.asarray(coeffs[:n_copy], dtype=np.float64)

    face_h = _get_face_height(mesh_transform, V_neutral)
    delta_pca = np.tensordot(beta, basis, axes=(0, 0))
    delta_loc = eval_local_rbf_deltas(V_neutral, local_handles, max_disp=0.10 * face_h)
    delta = delta_pca + delta_loc

    if lock_symmetry:
        sym_map = get_symmetry_vert_map(mesh_transform)
        delta_mir = delta[sym_map].copy()
        delta_mir[:, 0] = -delta_mir[:, 0]
        delta = 0.5 * (delta + delta_mir)

    V_new = V_neutral + delta

    shape = _find_editable_mesh_shape(mesh_transform)
    dag = camera_utils.get_dag_path(shape)
    fn_mesh = om2.MFnMesh(dag)
    mp_arr = om2.MPointArray([om2.MPoint(float(p[0]), float(p[1]), float(p[2])) for p in V_new])
    fn_mesh.setPoints(mp_arr, om2.MSpace.kObject)
    try:
        fn_mesh.updateSurface()
    except Exception:
        pass
    try:
        cmds.dgdirty(mesh_transform)
    except Exception:
        pass

    if update_pins:
        sync_pins_to_evaluated_mesh(mesh_transform)
    return True


def apply_identity_coeffs(
    mesh_transform: str,
    coeffs: List[float],
    update_pins: bool = True,
) -> bool:
    """Backward-compatible wrapper applying PCA `coeffs` + active state local elastic handles."""
    state = state_mod.GeoTrackerState.instance()
    return apply_face_shape(
        mesh_transform,
        coeffs,
        local_handles=state.local_reshape_handles,
        lock_symmetry=bool(getattr(state, "reshape_lock_symmetry", True)),
        update_pins=update_pins,
    )


def reset_face_shape(mesh_transform: str) -> Tuple[bool, str]:
    """Restore neutral ICT-FaceKit identity shape (beta = 0, no local elastic handles) preserving Pins."""
    if not is_reshapable_mesh(mesh_transform):
        return False, "Active mesh is not a reshapable ICT-FaceKit Head or Face Mask."

    state = state_mod.GeoTrackerState.instance()
    state.push_undo()
    bind_pins_to_surface(mesh_transform, state.pins)
    state.identity_coeffs = []
    state.local_reshape_handles = []
    apply_face_shape(
        mesh_transform,
        [],
        local_handles=[],
        lock_symmetry=bool(getattr(state, "reshape_lock_symmetry", True)),
        update_pins=True,
    )
    state.last_status = f"Reset '{mesh_transform}' back to neutral ICT-FaceKit shape."
    state.save_to_scene()
    state.notify()
    return True, state.last_status


# ---------------------------------------------------------------------------
# Dense Landmark Detection (MediaPipe 478 V2 256x256 + PFLD 68 fallback)
# ---------------------------------------------------------------------------

def _get_pfld_net():
    global _PFLD_NET_CACHE
    if _PFLD_NET_CACHE is not None:
        return _PFLD_NET_CACHE
    if not os.path.isfile(mesh_presets.PFLD_ONNX):
        return None
    net = cv2.dnn.readNetFromONNX(mesh_presets.PFLD_ONNX)
    _PFLD_NET_CACHE = net
    return net


def _get_mp478_session():
    global _MP478_SESSION_CACHE
    if _MP478_SESSION_CACHE is not None:
        return _MP478_SESSION_CACHE
    if not os.path.isfile(mesh_presets.MEDIAPIPE_FACE_ONNX):
        return None
    try:
        import onnxruntime as ort
        _MP478_SESSION_CACHE = ort.InferenceSession(
            mesh_presets.MEDIAPIPE_FACE_ONNX, providers=["CPUExecutionProvider"]
        )
        return _MP478_SESSION_CACHE
    except Exception:
        return None


def detect_dense_landmarks_with_crop(
    bgr_img: np.ndarray,
    preferred_backend: str = "auto",
) -> Optional[Tuple[Tuple[int, int, int, int], np.ndarray, Optional[np.ndarray], np.ndarray, str]]:
    """Detect face via YuNet and return (bbox, pts_xy_img, aux_arr, lm5_2d, backend)."""
    if preferred_backend == "GLR729":
        from maya_geotracker import gnm_model
        glr_det = gnm_model.detect_glr729_landmarks(bgr_img)
        if glr_det is not None:
            return glr_det
        pfld = detect_68_landmarks_2d(bgr_img)
        if pfld is not None:
            return pfld[0], pfld[1], None, pfld[2], "PFLD68"
        return None

    from maya_geotracker import face_align

    yh = face_align._detect_face_yunet(bgr_img)
    if yh is None:
        return None
    bbox, lm5_2d, _score = yh
    bx, by, bw, bh = bbox

    sess = _get_mp478_session()
    if sess is not None:
        try:
            r_eye = lm5_2d[0]
            l_eye = lm5_2d[1]
            roll_deg = float(np.degrees(np.arctan2(l_eye[1] - r_eye[1], l_eye[0] - r_eye[0])))
            cx = float(bx) + 0.50 * float(bw)
            cy = float(by) + 0.52 * float(bh)
            side = max(32.0, float(max(bw, bh)) * 1.48)
            M = cv2.getRotationMatrix2D((cx, cy), roll_deg, 256.0 / side)
            M[0, 2] += 128.0 - cx
            M[1, 2] += 128.0 - cy

            crop = cv2.warpAffine(
                bgr_img, M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            if float(np.mean(crop)) < 50.0:
                lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
                l_ch, a_ch, b_ch = cv2.split(lab)
                l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
                crop_in = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
            else:
                crop_in = crop

            rgb = cv2.cvtColor(crop_in, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
            inp_name = sess.get_inputs()[0].name
            outs = sess.run(None, {inp_name: rgb[None, ...]})
            coord_out = outs[0].reshape(-1, 3).astype(np.float64)
            presence_ok = True
            if len(outs) > 1 and outs[1].size == 1:
                logit = float(np.asarray(outs[1]).reshape(-1)[0])
                prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
                presence_ok = prob > 0.72

            if presence_ok and len(coord_out) >= 468:
                M_inv = cv2.invertAffineTransform(M)
                pts_xy = (coord_out[:, :2] @ M_inv[:, :2].T) + M_inv[:, 2]
                return bbox, pts_xy, coord_out, lm5_2d, "MP478"
        except Exception:
            pass

    pfld = detect_68_landmarks_2d(bgr_img)
    if pfld is not None:
        return pfld[0], pfld[1], None, pfld[2], "PFLD68"
    return None


def detect_dense_landmarks_2d(
    bgr_img: np.ndarray,
    preferred_backend: str = "auto",
) -> Optional[Tuple[Tuple[int, int, int, int], np.ndarray, np.ndarray, str]]:
    """Detect face via YuNet and extract dense landmarks (MP478 or GLR729, with PFLD68 fallback)."""
    det = detect_dense_landmarks_with_crop(bgr_img, preferred_backend=preferred_backend)
    if det is None:
        return None
    bbox, pts_xy, _crop_xyz, lm5_2d, backend = det
    return bbox, pts_xy, lm5_2d, backend


def detect_68_landmarks_2d(
    bgr_img: np.ndarray,
) -> Optional[Tuple[Tuple[int, int, int, int], np.ndarray, np.ndarray]]:
    """Detect face via YuNet and extract 68 Multi-PIE 2D landmarks via PFLD ONNX."""
    from maya_geotracker import face_align

    yh = face_align._detect_face_yunet(bgr_img)
    if yh is None:
        return None
    bbox, lm5_2d, _score = yh
    net = _get_pfld_net()
    if net is None:
        return None

    bx, by, bw, bh = bbox
    side = max(16, int(round(max(bw, bh) * 1.25)))
    cx = int(round(bx + bw * 0.5))
    cy = int(round(by + bh * 0.54))
    x0, y0 = cx - side // 2, cy - side // 2
    x1, y1 = x0 + side, y0 + side

    img_h, img_w = bgr_img.shape[:2]
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - img_w)
    pad_b = max(0, y1 - img_h)
    crop = bgr_img[max(0, y0):min(img_h, y1), max(0, x0):min(img_w, x1)]
    if crop.size == 0:
        return None
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)

    if float(np.mean(crop)) < 50.0:
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
        crop_in = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    else:
        crop_in = crop

    blob = cv2.dnn.blobFromImage(
        crop_in, scalefactor=1.0 / 255.0, size=(112, 112), mean=(0, 0, 0), swapRB=True, crop=False
    )
    net.setInput(blob)
    out_names = net.getUnconnectedOutLayersNames()
    outs = net.forward(out_names)
    coord_arr = min(outs, key=lambda a: abs(a.size - 196) if a.size in (136, 196) else 10**9).flatten()

    pts_norm = coord_arr.reshape(-1, 2).astype(np.float64)
    if len(pts_norm) == 98:
        pts68_norm = pts_norm[_WFLW_98_TO_IBUG_68]
    else:
        pts68_norm = pts_norm[:68]

    pts68_img = np.column_stack([
        float(x0) + pts68_norm[:, 0] * float(side),
        float(y0) + pts68_norm[:, 1] * float(side),
    ])
    return bbox, pts68_img, lm5_2d


def get_mesh_68_landmark_indices(mesh_transform: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (lm_slot_indices (M,), mesh_vert_indices (M,)) for Google GNM or ICT Head/Mask."""
    if get_head_model_type(mesh_transform) == "gnm":
        from maya_geotracker import gnm_model
        slots, dom_vids, _tv, _tb = gnm_model.get_gnm_68_landmarks(mesh_transform=mesh_transform)
        return slots, dom_vids
    lm68_full = _get_lm68_ids_full()
    if lm68_full is None or len(lm68_full) != 68:
        raise RuntimeError("Missing 68-landmark vertex map in ict_vfx_head_identity.npz.")

    n_v = _get_mesh_vertex_count(mesh_transform)
    neutral_full, _ = _get_identity_archive()
    vmap = _get_source_vert_map(mesh_transform, n_v, len(neutral_full))
    if vmap is not None:
        orig_to_sub = {ov: nv for nv, ov in enumerate(vmap)}
        slots = []
        m_verts = []
        for slot_idx, orig_vid in enumerate(lm68_full):
            sub_vid = orig_to_sub.get(int(orig_vid))
            if sub_vid is not None:
                slots.append(slot_idx)
                m_verts.append(sub_vid)
        return np.array(slots, dtype=np.int32), np.array(m_verts, dtype=np.int32)

    return np.arange(68, dtype=np.int32), lm68_full.astype(np.int32)


def _get_mesh_dense_landmark_mapping(mesh_transform: str) -> Optional[dict]:
    """Return dense surface landmark mapping (`GLR729` for GNM, `MP478` for ICT)."""
    if get_head_model_type(mesh_transform) == "gnm":
        from maya_geotracker import gnm_model
        return gnm_model.get_gnm_dense_landmark_mapping(mesh_transform=mesh_transform)
    arch = _get_mp468_archive()
    if arch is None:
        return None

    neutral_full, _ = _get_identity_archive()
    n_v = _get_mesh_vertex_count(mesh_transform)
    vmap = _get_source_vert_map(mesh_transform, n_v, len(neutral_full))
    orig_to_sub = {ov: nv for nv, ov in enumerate(vmap)} if vmap is not None else None

    tv_full = arch["tri_verts"]
    tb_full = arch["tri_bary"]
    mp_ids = arch["mp_indices"]
    wts = arch["weights"]
    is_c = arch["is_contour"]
    is_il = arch["is_inner_lip"]
    is_ex = arch["is_expr_sens"]
    cands_full = arch["contour_cand_verts"]

    keep_rows = []
    tri_verts_out = []
    for i, row in enumerate(tv_full):
        if orig_to_sub is not None:
            s0 = orig_to_sub.get(int(row[0]))
            s1 = orig_to_sub.get(int(row[1]))
            s2 = orig_to_sub.get(int(row[2]))
            if s0 is None or s1 is None or s2 is None:
                continue
            tri_verts_out.append([s0, s1, s2])
        else:
            tri_verts_out.append([int(row[0]), int(row[1]), int(row[2])])
        keep_rows.append(i)

    if len(keep_rows) < 24:
        return None

    idx_arr = np.array(keep_rows, dtype=np.int32)
    if orig_to_sub is not None:
        cands_out = np.array([orig_to_sub[int(v)] for v in cands_full if int(v) in orig_to_sub], dtype=np.int32)
    else:
        cands_out = np.asarray(cands_full, dtype=np.int32)

    return {
        "mp_indices": mp_ids[idx_arr],
        "tri_verts": np.array(tri_verts_out, dtype=np.int32),
        "tri_bary": tb_full[idx_arr].astype(np.float64),
        "weights": wts[idx_arr].astype(np.float64),
        "is_contour": is_c[idx_arr].astype(bool),
        "is_inner_lip": is_il[idx_arr].astype(bool),
        "is_expr_sens": is_ex[idx_arr].astype(bool),
        "contour_cand_verts": cands_out,
    }


# ---------------------------------------------------------------------------
# Internal Solvers: Symmetry, Focal Update, Sliding Contours & Local Elastic RBF
# ---------------------------------------------------------------------------

def _symmetrize_pca_basis(
    basis: np.ndarray,
    sym_map: np.ndarray,
) -> np.ndarray:
    """Return left-right mirrored-average PCA basis `(K, N_v, 3)`."""
    basis_mir = basis[:, sym_map, :].copy()
    basis_mir[:, :, 0] = -basis_mir[:, :, 0]
    return 0.5 * (basis + basis_mir)


def _apply_focal_scale_to_camera_and_rays(
    cam_transform: str,
    f_scale: float,
    state: "state_mod.GeoTrackerState",
) -> None:
    """Scale `cameraShape.focalLength` by `f_scale` and keep all stored pin rays consistent."""
    if abs(f_scale - 1.0) <= 1e-4:
        return
    cam_shapes = cmds.listRelatives(cam_transform, shapes=True, type="camera") or []
    if not cam_shapes:
        return
    old_fl = float(cmds.getAttr(f"{cam_shapes[0]}.focalLength"))
    new_fl = float(np.clip(old_fl * float(f_scale), 18.0, 200.0))
    actual_scale = new_fl / max(1e-4, old_fl)
    cmds.setAttr(f"{cam_shapes[0]}.focalLength", new_fl)
    for _f, tmap in state.targets_by_frame.items():
        for pid, (rx, ry) in list(tmap.items()):
            tmap[pid] = (float(rx) / actual_scale, float(ry) / actual_scale)


def _compute_smooth_vertex_normals(V: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v0 = V[tris[:, 0]]
    v1 = V[tris[:, 1]]
    v2 = V[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(V)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(norms, 1e-8)


def _get_mesh_triangles_np(mesh_transform: str) -> np.ndarray:
    shape = _find_editable_mesh_shape(mesh_transform)
    dag = camera_utils.get_dag_path(shape)
    fn_mesh = om2.MFnMesh(dag)
    _cnts, tri_verts = fn_mesh.getTriangles()
    return np.asarray(tri_verts, dtype=np.int32).reshape(-1, 3)


def _update_sliding_contour_targets(
    V_cur_unscaled: np.ndarray,
    V_neutral: np.ndarray,
    basis_eff: np.ndarray,
    scale: np.ndarray,
    tris_mesh: np.ndarray,
    contour_cand_verts: np.ndarray,
    p0_base: np.ndarray,
    d_base: np.ndarray,
    is_contour: np.ndarray,
    frame_obs: List[dict],
    rvecs: List[np.ndarray],
    tvecs: List[np.ndarray],
    K_list: List[np.ndarray],
    dist_coeffs: Optional[np.ndarray],
    lm_ref_vids: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dynamically re-bind receding cheek/jaw contour landmarks and mask hidden profile landmarks."""
    n_frames = len(frame_obs)
    n_pts = len(p0_base)
    p0_per_frame = np.broadcast_to(p0_base[None, :, :], (n_frames, n_pts, 3)).copy()
    d_per_frame = np.broadcast_to(d_base[None, :, :, :], (n_frames, n_pts, basis_eff.shape[0], 3)).copy()
    vis_mask = np.ones((n_frames, n_pts), dtype=bool)

    if len(tris_mesh) == 0:
        return p0_per_frame, d_per_frame, vis_mask

    V_cur_scaled = V_cur_unscaled * scale
    vn_scaled = _compute_smooth_vertex_normals(V_cur_scaled, tris_mesh)
    c_indices = np.where(is_contour)[0]
    has_contour_cands = len(contour_cand_verts) >= 16 and len(c_indices) > 0
    cand_pts_scaled = V_cur_scaled[contour_cand_verts] if has_contour_cands else np.empty((0, 3), dtype=np.float64)
    cand_nrm = vn_scaled[contour_cand_verts] if has_contour_cands else np.empty((0, 3), dtype=np.float64)

    for m, fd in enumerate(frame_obs):
        R_m, _ = cv2.Rodrigues(rvecs[m].reshape(3, 1))
        t_m = tvecs[m].reshape(3, 1)
        K_m = K_list[m]

        # Yaw angle in camera space (object +Z faces -Z_cv at frontal)
        fwd_cv = R_m[:, 2]
        yaw_deg = float(np.degrees(np.arctan2(fwd_cv[0], -fwd_cv[2])))
        if abs(yaw_deg) < 12.0:
            continue

        # On steeper turns, downweight/mask non-contour landmarks on the far occluded side of head
        if abs(yaw_deg) >= 25.0 and lm_ref_vids is not None and len(lm_ref_vids) == n_pts:
            lm_cv = (p0_base @ R_m.T) + t_m.T
            lm_vdir = -lm_cv / np.maximum(np.linalg.norm(lm_cv, axis=1, keepdims=True), 1e-6)
            lm_ncv = vn_scaled[lm_ref_vids] @ R_m.T
            ndotv_lm = np.sum(lm_ncv * lm_vdir, axis=1)
            vis_mask[m, (~is_contour) & (ndotv_lm < 0.05)] = False

        if not has_contour_cands:
            continue

        # Project candidate contour vertices & compute camera-space view dot normal
        cand_cv = (cand_pts_scaled @ R_m.T) + t_m.T
        c_norms = np.linalg.norm(cand_cv, axis=1, keepdims=True)
        v_dir = -cand_cv / np.maximum(c_norms, 1e-6)
        n_cv = cand_nrm @ R_m.T
        ndotv = np.sum(n_cv * v_dir, axis=1)

        grazing = (ndotv >= -0.20) & (ndotv <= 0.42) & (cand_cv[:, 2] > 1e-3)
        if int(np.sum(grazing)) < 8:
            continue

        graz_idx = np.where(grazing)[0]
        proj_graz, _ = cv2.projectPoints(cand_pts_scaled[graz_idx], rvecs[m].reshape(3, 1), t_m, K_m, dist_coeffs)
        uv_graz = proj_graz.reshape(-1, 2)

        obs = fd["obs_uv"]
        u_mid = float(np.median(obs[:, 0]))
        face_span_y = max(30.0, float(obs[:, 1].max() - obs[:, 1].min()))

        P_c_cv = (p0_base[c_indices] @ R_m.T) + t_m.T
        lm_side_screen = obs[c_indices, 0] - u_mid
        graz_side_screen = uv_graz[:, 0] - u_mid
        # Receding contour lies on the horizontal side the nose points toward
        receding_sign = 1.0 if yaw_deg > 0.0 else -1.0

        for ci_pos, j in enumerate(c_indices):
            if lm_side_screen[ci_pos] * receding_sign <= 0.0:
                continue
            dy = np.abs(uv_graz[:, 1] - obs[j, 1])
            same_side = (graz_side_screen * receding_sign) > 0.0
            ok_band = same_side & (dy <= 0.12 * face_span_y)
            if not np.any(ok_band):
                continue
            d2_uv = np.sum((uv_graz - obs[j]) ** 2, axis=1)
            d2_uv = np.where(ok_band, d2_uv, 1e12)
            best_g = int(np.argmin(d2_uv))
            if d2_uv[best_g] < (0.16 * face_span_y) ** 2:
                vid = int(contour_cand_verts[graz_idx[best_g]])
                p0_per_frame[m, j] = V_neutral[vid] * scale
                d_per_frame[m, j] = basis_eff[:, vid, :] * scale
            else:
                if P_c_cv[ci_pos, 2] > float(np.median(cand_cv[:, 2])) + 1.0:
                    vis_mask[m, j] = False

    return p0_per_frame, d_per_frame, vis_mask


def _solve_local_elastic_rbf(
    V_neutral: np.ndarray,
    V_pca_unscaled: np.ndarray,
    scale: np.ndarray,
    frame_obs: List[dict],
    rvecs: List[np.ndarray],
    tvecs: List[np.ndarray],
    K_list: List[np.ndarray],
    dist_coeffs: Optional[np.ndarray],
    ctrl_points_neutral: np.ndarray,
    obs_list: List[dict],
    rigidity: float,
    lock_symmetry: bool,
    n_iters: int = 2,
    is_auto: bool = False,
    face_h: Optional[float] = None,
) -> List[dict]:
    """Solve scale-invariant symmetric Gaussian RBF local surface deformation via Gauss-Newton."""
    if float(rigidity) >= 10.0 or len(ctrl_points_neutral) == 0 or not obs_list:
        return []

    if face_h is None or float(face_h) <= 1.0:
        face_h = max(1.0, float(V_neutral[:, 1].max() - V_neutral[:, 1].min()))
    else:
        face_h = float(face_h)
    sigma = (0.22 if is_auto else 0.16) * face_h
    inv_2sig2 = 0.5 / (sigma * sigma)

    # Deduplicate control centers with generous spacing to keep RBF matrix well-conditioned
    min_sep = (0.70 if is_auto else 0.35) * sigma
    max_ctrl = 20 if is_auto else 40
    ctrl_unique: List[np.ndarray] = []
    for pt in ctrl_points_neutral:
        p = np.asarray(pt, dtype=np.float64)
        p_check = p.copy()
        if lock_symmetry and p_check[0] < 0.0:
            p_check[0] = -p_check[0]
        if any(np.linalg.norm(p_check - c) < min_sep for c in ctrl_unique):
            continue
        if lock_symmetry and p[0] < -0.15:
            ctrl_unique.append(np.array([-p[0], p[1], p[2]], dtype=np.float64))
        else:
            ctrl_unique.append(p.copy())
        if len(ctrl_unique) >= max_ctrl:
            break

    if not ctrl_unique:
        return []
    C_u = np.array(ctrl_unique, dtype=np.float64)  # (M_u, 3)
    m_u = len(C_u)

    def _eval_basis_matrices(pts_neu: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        d2_p = np.sum((pts_neu[:, None, :] - C_u[None, :, :]) ** 2, axis=2)
        phi_p = np.exp(-d2_p * inv_2sig2)
        if not lock_symmetry:
            return phi_p, phi_p
        C_mir = C_u.copy()
        C_mir[:, 0] = -C_mir[:, 0]
        d2_m = np.sum((pts_neu[:, None, :] - C_mir[None, :, :]) ** 2, axis=2)
        phi_m = np.exp(-d2_m * inv_2sig2)
        return 0.5 * (phi_p - phi_m), 0.5 * (phi_p + phi_m)

    Kx_cc, Kyz_cc = _eval_basis_matrices(C_u)

    # Precompute observation basis blocks per frame
    obs_cached = []
    total_obs_rows = 0
    for item in obs_list:
        pts_neu = np.asarray(item["pts_neu"], dtype=np.float64)
        pts_base_unscaled = np.asarray(item["pts_base_unscaled"], dtype=np.float64)
        pts_expr_scaled = np.asarray(item["pts_expr_scaled"], dtype=np.float64)
        obs_uv = np.asarray(item["obs_uv"], dtype=np.float64)
        weights = np.asarray(item["weights"], dtype=np.float64)
        if len(pts_neu) == 0:
            continue
        Kx_p, Kyz_p = _eval_basis_matrices(pts_neu)
        obs_cached.append({
            "frame_idx": int(item["frame_idx"]),
            "pts_neu": pts_neu,
            "pts_base_unscaled": pts_base_unscaled,
            "pts_expr_scaled": pts_expr_scaled,
            "obs_uv": obs_uv,
            "weights": weights,
            "Kx": Kx_p,
            "Kyz": Kyz_p,
        })
        total_obs_rows += len(pts_neu)

    if total_obs_rows == 0:
        return []

    def _mean_unweighted_err(handles_eval: Optional[List[dict]]) -> float:
        all_e: List[float] = []
        for oc in obs_cached:
            m = oc["frame_idx"]
            rv = rvecs[m].reshape(3, 1)
            tv = tvecs[m].reshape(3, 1)
            d_loc = eval_local_rbf_deltas(oc["pts_neu"], handles_eval) if handles_eval else 0.0
            P_sc = (oc["pts_base_unscaled"] + d_loc) * scale + oc["pts_expr_scaled"]
            proj, _ = cv2.projectPoints(P_sc, rv, tv, K_list[m], dist_coeffs)
            errs = np.linalg.norm(proj.reshape(-1, 2) - oc["obs_uv"], axis=1)
            all_e.extend(errs.tolist())
        return float(np.mean(all_e)) if all_e else 0.0

    err_before = _mean_unweighted_err(None)

    # Guaranteed-PSD smoothness matrix normalized dynamically to camera pixel Hessian scale
    M_x_psd = (Kx_cc.T @ Kx_cc) + 0.35 * np.eye(m_u)
    M_yz_psd = (Kyz_cc.T @ Kyz_cc) + 0.35 * np.eye(m_u)
    z_mult = 1.8 if len(frame_obs) == 1 else 1.0
    R_unit = np.zeros((3 * m_u, 3 * m_u), dtype=np.float64)
    R_unit[0:m_u, 0:m_u] = M_x_psd
    R_unit[m_u:2*m_u, m_u:2*m_u] = M_yz_psd
    R_unit[2*m_u:3*m_u, 2*m_u:3*m_u] = M_yz_psd * z_mult

    auto_reg = 0.16 if len(frame_obs) >= 2 else 0.28
    alpha_reg = (auto_reg if is_auto else 0.045) * ((float(rigidity) / 3.5) ** 1.5)
    R_reg: Optional[np.ndarray] = None
    w_vec = np.zeros(3 * m_u, dtype=np.float64)

    for _it in range(max(1, int(n_iters))):
        wx = w_vec[0:m_u]
        wy = w_vec[m_u:2*m_u]
        wz = w_vec[2*m_u:3*m_u]

        H_data = np.zeros((3 * m_u, 3 * m_u), dtype=np.float64)
        g_data = np.zeros(3 * m_u, dtype=np.float64)

        for oc in obs_cached:
            m = oc["frame_idx"]
            rv = rvecs[m].reshape(3, 1)
            tv = tvecs[m].reshape(3, 1)
            R_m, _ = cv2.Rodrigues(rv)
            K_m = K_list[m]
            fx, fy = float(K_m[0, 0]), float(K_m[1, 1])

            dx_pts = oc["Kx"] @ wx
            dy_pts = oc["Kyz"] @ wy
            dz_pts = oc["Kyz"] @ wz
            d_local = np.column_stack([dx_pts, dy_pts, dz_pts])
            P_scaled = (oc["pts_base_unscaled"] + d_local) * scale + oc["pts_expr_scaled"]

            proj, _ = cv2.projectPoints(P_scaled, rv, tv, K_m, dist_coeffs)
            res_uv = oc["obs_uv"] - proj.reshape(-1, 2)  # (N_p, 2)

            P_cv = (P_scaled @ R_m.T) + tv.T
            z = np.maximum(P_cv[:, 2], 1e-4)
            inv_z = 1.0 / z
            inv_z2 = inv_z * inv_z

            J_u_cam = np.stack([fx * inv_z, np.zeros_like(z), -fx * P_cv[:, 0] * inv_z2], axis=1)
            J_v_cam = np.stack([np.zeros_like(z), fy * inv_z, -fy * P_cv[:, 1] * inv_z2], axis=1)
            Ju_pt = (J_u_cam @ R_m) * scale[None, :]
            Jv_pt = (J_v_cam @ R_m) * scale[None, :]

            wt = oc["weights"]
            Au = np.hstack([
                Ju_pt[:, 0:1] * oc["Kx"],
                Ju_pt[:, 1:2] * oc["Kyz"],
                Ju_pt[:, 2:3] * oc["Kyz"],
            ]) * wt[:, None]
            Av = np.hstack([
                Jv_pt[:, 0:1] * oc["Kx"],
                Jv_pt[:, 1:2] * oc["Kyz"],
                Jv_pt[:, 2:3] * oc["Kyz"],
            ]) * wt[:, None]

            ru = res_uv[:, 0] * wt
            rv_res = res_uv[:, 1] * wt

            H_data += (Au.T @ Au) + (Av.T @ Av)
            g_data += (Au.T @ ru) + (Av.T @ rv_res)

        if R_reg is None:
            diag_d = np.diag(H_data)
            pos_d = diag_d[diag_d > 1e-6]
            h_scale = float(np.median(pos_d)) if len(pos_d) > 0 else 1.0
            R_reg = (h_scale * alpha_reg) * R_unit

        H = H_data + R_reg + (1e-5 * np.eye(3 * m_u))
        g = g_data - (R_reg @ w_vec)

        try:
            dw = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w_vec += dw
        if float(np.max(np.abs(dw))) < 1e-4:
            break

    handles: List[dict] = []
    for j in range(m_u):
        wx, wy, wz = float(w_vec[j]), float(w_vec[m_u + j]), float(w_vec[2 * m_u + j])
        if max(abs(wx), abs(wy), abs(wz)) < 1e-4:
            continue
        cx, cy, cz = float(C_u[j, 0]), float(C_u[j, 1]), float(C_u[j, 2])
        if lock_symmetry:
            if abs(cx) < 0.08:
                handles.append({"pos": [0.0, cy, cz], "w": [0.0, wy, wz], "sigma": float(sigma)})
            else:
                handles.append({"pos": [cx, cy, cz], "w": [0.5 * wx, 0.5 * wy, 0.5 * wz], "sigma": float(sigma)})
                handles.append({"pos": [-cx, cy, cz], "w": [-0.5 * wx, 0.5 * wy, 0.5 * wz], "sigma": float(sigma)})
        else:
            handles.append({"pos": [cx, cy, cz], "w": [wx, wy, wz], "sigma": float(sigma)})

    if not handles:
        return []

    # Uniformly scale handles if actual surface displacement exceeds safety ceiling (preserves smoothness)
    auto_max_frac = 0.085 if len(frame_obs) >= 2 else 0.055
    max_allowed = (auto_max_frac if is_auto else 0.10) * face_h
    surf_disp = eval_local_rbf_deltas(V_neutral, handles)
    max_v_disp = float(np.max(np.linalg.norm(surf_disp, axis=1)))
    if max_v_disp > max_allowed and max_v_disp > 1e-8:
        sc = float(max_allowed / max_v_disp)
        for h_item in handles:
            h_item["w"] = [float(v) * sc for v in h_item["w"]]

    # Monotonic acceptance check: only keep local elastic polish if it improves unweighted fit
    err_after = _mean_unweighted_err(handles)
    if err_after >= err_before - 1e-3:
        return []

    return handles


# ---------------------------------------------------------------------------
# Manual Pin Multi-Angle FaceBuilder Reshape (PCA + Focal + Elastic RBF)
# ---------------------------------------------------------------------------

def solve_reshape_from_pins(
    multi_frame: bool = True,
    rigidity: Optional[float] = None,
    keyframe: bool = True,
    fit_expressions: Optional[bool] = None,
    lock_symmetry: Optional[bool] = None,
    estimate_focal: Optional[bool] = None,
    fast_interactive: bool = False,
) -> Tuple[bool, float, str]:
    """Jointly optimize 6-DoF pose(s), 3DMM identity, optional focal, and symmetric local RBF from Pins."""
    state = state_mod.GeoTrackerState.instance()
    mesh = state.mesh_transform
    cam = state.camera_transform

    if not mesh or not cmds.objExists(mesh) or not cam or not cmds.objExists(cam):
        return False, 0.0, "Select a valid Target Mesh and Camera first."
    if not is_reshapable_mesh(mesh):
        return False, 0.0, "Reshape Face supports 'Head (VFX Clean)' and 'Face Mask (VFX Front)' presets."

    V_neutral, basis = load_identity_basis(mesh)
    k_cnt = basis.shape[0]
    bind_pins_to_surface(mesh, state.pins)

    use_sym = bool(getattr(state, "reshape_lock_symmetry", True)) if lock_symmetry is None else bool(lock_symmetry)
    use_focal = bool(getattr(state, "reshape_estimate_focal", False)) if estimate_focal is None else bool(estimate_focal)
    use_expr = bool(getattr(state, "reshape_fit_expressions", False)) if fit_expressions is None else bool(fit_expressions)

    sym_map = get_symmetry_vert_map(mesh) if use_sym else None
    basis_eff = _symmetrize_pca_basis(basis, sym_map) if use_sym and sym_map is not None else basis

    exp_loaded = load_expression_basis(mesh) if use_expr else None
    exp_names: List[str] = []
    e_cnt = 0
    if exp_loaded is not None:
        exp_names, exp_basis = exp_loaded
        e_cnt = len(exp_names)
    else:
        exp_basis = None

    cur_f = state.current_frame()
    if multi_frame:
        pinned = state.get_pinned_frames()
        selected_frames = [
            f for f in pinned
            if len([p for p in state.pins if p.pin_id in state.targets_by_frame.get(f, {})]) >= 2
        ]
        if not selected_frames:
            selected_frames = [cur_f]
    else:
        selected_frames = [cur_f]

    total_obs = sum(
        len([p for p in state.pins if p.pin_id in state.targets_by_frame.get(f, {})])
        for f in selected_frames
    )
    if total_obs < 4:
        return False, 0.0, "Place at least 4 Pins (across 1 or more angles) to Reshape Face."

    scale = camera_utils.get_mesh_scale(mesh)
    dist_coeffs = camera_utils.get_dist_coeffs(state.lens_k1, state.lens_k2)
    has_dist = dist_coeffs is not None
    k1 = float(dist_coeffs[0]) if has_dist else 0.0
    k2 = float(dist_coeffs[1]) if has_dist else 0.0

    pin_id_to_idx = {p.pin_id: i for i, p in enumerate(state.pins)}
    p0_pins_neu = np.zeros((len(state.pins), 3), dtype=np.float64)
    p0_pins = np.zeros((len(state.pins), 3), dtype=np.float64)
    d_pins = np.zeros((len(state.pins), k_cnt, 3), dtype=np.float64)
    e_pins = np.zeros((len(state.pins), e_cnt, 3), dtype=np.float64) if e_cnt > 0 else None
    n_verts_id = len(V_neutral)

    for i, pin in enumerate(state.pins):
        if pin.tri_verts is not None and pin.tri_bary is not None:
            v0, v1, v2 = pin.tri_verts
            b0, b1, b2 = pin.tri_bary
            if 0 <= v0 < n_verts_id and 0 <= v1 < n_verts_id and 0 <= v2 < n_verts_id:
                p_neu = b0 * V_neutral[v0] + b1 * V_neutral[v1] + b2 * V_neutral[v2]
                p0_pins_neu[i] = p_neu
                p0_pins[i] = p_neu * scale
                d_pins[i] = (b0 * basis_eff[:, v0] + b1 * basis_eff[:, v1] + b2 * basis_eff[:, v2]) * scale
                if e_pins is not None and exp_basis is not None:
                    e_pins[i] = (b0 * exp_basis[:, v0] + b1 * exp_basis[:, v1] + b2 * exp_basis[:, v2]) * scale
                continue
        p_neu = np.array(pin.local_pos, dtype=np.float64)
        p0_pins_neu[i] = p_neu
        p0_pins[i] = p_neu * scale

    from maya_geotracker import face_tracker
    existing_bs_list = face_tracker.find_blendshape_nodes(mesh)
    existing_bs = existing_bs_list[0] if existing_bs_list else None

    view = camera_utils.get_view_for_camera(cam)
    K_view, _w, _h = camera_utils.get_viewport_intrinsics(view)

    frame_data = []
    orig_t = cmds.currentTime(query=True)
    try:
        for f in selected_frames:
            if f != state.current_frame():
                cmds.currentTime(f, edit=True)
            tmap = state.targets_by_frame.get(f, {})
            active_pins = [p for p in state.pins if p.pin_id in tmap]
            if not active_pins:
                continue
            p_indices = np.array([pin_id_to_idx[p.pin_id] for p in active_pins], dtype=np.int32)
            obs_uv = np.array(
                [camera_utils.ray_to_cv_pixel(*tmap[p.pin_id], K_view) for p in active_pins],
                dtype=np.float64,
            )
            R_init, t_init = camera_utils.get_object_to_cv_cam(mesh, cam)
            rv_init, _ = cv2.Rodrigues(R_init)
            alpha0 = _read_frame_expression_weights(existing_bs, exp_names, f) if e_cnt > 0 else np.empty(0, dtype=np.float64)
            frame_data.append({
                "frame": f,
                "active_pins": active_pins,
                "p_indices": p_indices,
                "obs_uv": obs_uv,
                "K": K_view.copy(),
                "rvec0": rv_init.reshape(3),
                "tvec0": t_init.reshape(3),
                "alpha0": alpha0,
            })
    finally:
        cmds.currentTime(orig_t, edit=True)

    if not frame_data:
        return False, 0.0, "No active Pin targets found on selected frames."

    rig_val = float(rigidity) if rigidity is not None else float(state.reshape_rigidity)
    prior_w = rig_val * math.sqrt(max(1, len(frame_data)))
    mode_weights = 1.0 + 0.15 * (np.arange(k_cnt, dtype=np.float64) / float(max(1, k_cnt)))
    # Heavy expression prior ensures neutral expressions stay near 0 rather than distorting face bones
    exp_prior_w = 5.0

    beta0 = np.zeros(k_cnt, dtype=np.float64)
    if state.identity_coeffs:
        n_copy = min(k_cnt, len(state.identity_coeffs))
        beta0[:n_copy] = np.clip(state.identity_coeffs[:n_copy], -3.0, 3.0)

    n_frames = len(frame_data)
    if use_focal and n_frames < 2:
        # Jointly solving focal length + 30 PCA modes on a single frame is Z-depth degenerate
        use_focal = False
    pose_dim = n_frames * 6
    id_end = pose_dim + k_cnt
    expr_end = id_end + (n_frames * e_cnt)
    focal_idx = expr_end if use_focal else -1

    alpha_inits = [fd["alpha0"] for fd in frame_data] if e_cnt > 0 else []
    extra_f = [np.array([1.0], dtype=np.float64)] if use_focal else []
    x0 = np.concatenate(
        [np.concatenate([fd["rvec0"], fd["tvec0"]]) for fd in frame_data] + [beta0] + alpha_inits + extra_f
    )
    lb = np.full_like(x0, -np.inf)
    ub = np.full_like(x0, np.inf)
    lb[pose_dim:id_end] = -3.0
    ub[pose_dim:id_end] = 3.0
    if e_cnt > 0:
        lb[id_end:expr_end] = 0.0
        ub[id_end:expr_end] = 1.0
    if use_focal:
        lb[focal_idx] = 0.70
        ub[focal_idx] = 1.45
    focal_prior_w = 2.0

    def residuals(params: np.ndarray) -> np.ndarray:
        beta = params[pose_dim:id_end]
        f_sc = float(params[focal_idx]) if use_focal else 1.0
        res_parts = []
        P_id_all = p0_pins + np.einsum("k,pkc->pc", beta, d_pins)

        for m, fd in enumerate(frame_data):
            rv = params[m * 6: m * 6 + 3]
            tv = params[m * 6 + 3: m * 6 + 6]
            R_m, _ = cv2.Rodrigues(rv.reshape(3, 1))
            p_idx = fd["p_indices"]
            P_sub = P_id_all[p_idx]
            if e_cnt > 0 and e_pins is not None:
                a_start = id_end + m * e_cnt
                alpha_m = params[a_start: a_start + e_cnt]
                P_sub = P_sub + np.einsum("e,pec->pc", alpha_m, e_pins[p_idx])
                res_parts.append(alpha_m * exp_prior_w)
            P_cv = (P_sub @ R_m.T) + tv.reshape(1, 3)
            z = np.maximum(P_cv[:, 2], 1e-4)
            xn = P_cv[:, 0] / z
            yn = P_cv[:, 1] / z
            if has_dist:
                r2 = xn * xn + yn * yn
                rad = 1.0 + k1 * r2 + k2 * r2 * r2
                xn = xn * rad
                yn = yn * rad
            K_m = fd["K"]
            u_hat = (K_m[0, 0] * f_sc) * xn + K_m[0, 2]
            v_hat = (K_m[1, 1] * f_sc) * yn + K_m[1, 2]
            obs = fd["obs_uv"]
            diff = np.empty(len(obs) * 2, dtype=np.float64)
            diff[0::2] = u_hat - obs[:, 0]
            diff[1::2] = v_hat - obs[:, 1]
            res_parts.append(diff)

        res_parts.append(beta * prior_w * mode_weights)
        if use_focal:
            res_parts.append(np.array([(f_sc - 1.0) * focal_prior_w], dtype=np.float64))
        return np.concatenate(res_parts)

    if not fast_interactive:
        state.push_undo()

    sol = least_squares(
        residuals,
        x0,
        bounds=(lb, ub),
        method="trf",
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=18 if fast_interactive else (65 if (multi_frame or e_cnt > 0 or use_focal) else 30),
    )

    f_scale_solved = float(np.clip(sol.x[focal_idx], 0.70, 1.45)) if use_focal else 1.0
    if use_focal and abs(f_scale_solved - 1.0) > 1e-4:
        _apply_focal_scale_to_camera_and_rays(cam, f_scale_solved, state)
        for fd in frame_data:
            fd["K"][0, 0] *= f_scale_solved
            fd["K"][1, 1] *= f_scale_solved

    beta_new = np.clip(sol.x[pose_dim:id_end], -3.0, 3.0)
    V_pca = V_neutral + np.tensordot(beta_new, basis_eff, axes=(0, 0))

    solved_alphas: List[np.ndarray] = []
    if e_cnt > 0:
        for m in range(n_frames):
            a_start = id_end + m * e_cnt
            solved_alphas.append(np.clip(sol.x[a_start: a_start + e_cnt], 0.0, 1.0))

    rvecs_sol = [sol.x[m * 6: m * 6 + 3].copy() for m in range(n_frames)]
    tvecs_sol = [sol.x[m * 6 + 3: m * 6 + 6].copy() for m in range(n_frames)]
    K_sol = [fd["K"] for fd in frame_data]

    # Stage 3: Symmetric Local Elastic RBF Deformation around active Pins
    pin_obs_list = []
    active_ctrl_pts = []
    seen_ctrl_ids = set()
    delta_pca_pins = np.einsum("k,pkc->pc", beta_new, d_pins) / np.maximum(scale, 1e-6)
    for m, fd in enumerate(frame_data):
        p_idx = fd["p_indices"]
        for pid_local in p_idx:
            if int(pid_local) not in seen_ctrl_ids:
                seen_ctrl_ids.add(int(pid_local))
                active_ctrl_pts.append(p0_pins_neu[int(pid_local)])
        pts_base_u = p0_pins_neu[p_idx] + delta_pca_pins[p_idx]
        if e_cnt > 0 and e_pins is not None:
            pts_expr_s = np.einsum("e,pec->pc", solved_alphas[m], e_pins[p_idx])
        else:
            pts_expr_s = np.zeros((len(p_idx), 3), dtype=np.float64)
        pin_obs_list.append({
            "frame_idx": m,
            "pts_neu": p0_pins_neu[p_idx],
            "pts_base_unscaled": pts_base_u,
            "pts_expr_scaled": pts_expr_s,
            "obs_uv": fd["obs_uv"],
            "weights": np.ones(len(p_idx), dtype=np.float64),
        })

    ctrl_arr = np.array(active_ctrl_pts, dtype=np.float64) if active_ctrl_pts else np.empty((0, 3), dtype=np.float64)
    face_h = _get_face_height(mesh, V_neutral)
    local_handles = _solve_local_elastic_rbf(
        V_neutral,
        V_pca,
        scale,
        frame_data,
        rvecs_sol,
        tvecs_sol,
        K_sol,
        dist_coeffs,
        ctrl_arr,
        pin_obs_list,
        rigidity=rig_val,
        lock_symmetry=use_sym,
        n_iters=1 if fast_interactive else 2,
        face_h=face_h,
    )

    state.identity_coeffs = [float(v) for v in beta_new]
    state.local_reshape_handles = local_handles
    apply_face_shape(mesh, state.identity_coeffs, local_handles=local_handles, lock_symmetry=use_sym, update_pins=False)

    max_alpha = float(max((float(np.max(a)) for a in solved_alphas), default=0.0))
    bs_node_active = existing_bs
    if e_cnt > 0 and (existing_bs is not None or max_alpha > 0.05):
        bs_node_active = _ensure_blendshape_node(mesh)

    # Read back final neutral-evaluated pin points for exact error measurement
    delta_loc_pins = eval_local_rbf_deltas(p0_pins_neu, local_handles, max_disp=0.10 * face_h) * scale
    P_shape_pins = p0_pins + np.einsum("k,pkc->pc", beta_new, d_pins) + delta_loc_pins

    cur_mean_err = 0.0
    cur_expr_summary = ""
    all_errs: List[float] = []
    try:
        for m, fd in enumerate(frame_data):
            f_num = fd["frame"]
            if f_num != state.current_frame():
                cmds.currentTime(f_num, edit=True)
            do_key = bool(keyframe or state.auto_keyframe)
            if e_cnt > 0 and bs_node_active:
                _apply_frame_expression_weights(bs_node_active, exp_names, solved_alphas[m], f_num, do_key)

            rv = rvecs_sol[m]
            tv = tvecs_sol[m].reshape(3, 1)
            R_m, _ = cv2.Rodrigues(rv.reshape(3, 1))
            animated_node = camera_utils.apply_cv_pose(
                mesh, cam, R_m, tv, track_mode=state.track_mode
            )
            if do_key:
                attrs = ["tx", "ty", "tz", "rx", "ry", "rz"]
                cmds.setKeyframe(animated_node, attribute=attrs)
                try:
                    cmds.keyframe(
                        animated_node,
                        attribute=attrs,
                        time=(f_num, f_num),
                        edit=True,
                        tickDrawSpecial=True,
                    )
                except Exception:
                    pass

            p_idx = fd["p_indices"]
            P_f = P_shape_pins[p_idx]
            if e_cnt > 0 and e_pins is not None:
                P_f = P_f + np.einsum("e,pec->pc", solved_alphas[m], e_pins[p_idx])
            proj, _ = cv2.projectPoints(P_f, rv.reshape(3, 1), tv, fd["K"], dist_coeffs)
            errs = np.linalg.norm(proj.reshape(-1, 2) - fd["obs_uv"], axis=1)
            all_errs.extend(errs.tolist())
            if f_num == cur_f:
                for pin, err in zip(fd["active_pins"], errs):
                    pin.error_px = float(err)
                cur_mean_err = float(np.mean(errs)) if len(errs) else 0.0
                if e_cnt > 0:
                    cur_expr_summary = _format_top_expressions(exp_names, solved_alphas[m])
    finally:
        if state.current_frame() != cur_f:
            cmds.currentTime(cur_f, edit=True)

    sync_pins_to_evaluated_mesh(mesh)
    overall_err = float(np.mean(all_errs)) if all_errs else cur_mean_err
    state.last_mean_error = cur_mean_err if cur_mean_err > 0.0 else overall_err
    beta_norm = float(np.linalg.norm(beta_new))
    if not cur_expr_summary and solved_alphas:
        cur_expr_summary = _format_top_expressions(exp_names, solved_alphas[0])

    fl_suffix = ""
    if use_focal:
        cam_shapes = cmds.listRelatives(cam, shapes=True, type="camera") or []
        if cam_shapes:
            fl_now = float(cmds.getAttr(f"{cam_shapes[0]}.focalLength"))
            fl_suffix = f" | FL: {fl_now:.1f}mm"
    el_suffix = f" + {len(local_handles)} RBF" if local_handles else ""
    expr_suffix = f" | Expr: {cur_expr_summary}" if cur_expr_summary else ""
    msg = (
        f"Reshaped '{mesh}' ({n_frames}f, {total_obs} pins{el_suffix}) | "
        f"Err: {overall_err:.2f} px | ||b||={beta_norm:.2f}{fl_suffix}{expr_suffix}"
    )
    state.last_status = msg
    if not fast_interactive:
        state.save_to_scene()
    state.notify()
    return True, overall_err, msg


# ---------------------------------------------------------------------------
# 1-Click Neural Auto-Reshape (MediaPipe 478 / PFLD + Sliding Contour + RBF)
# ---------------------------------------------------------------------------

def auto_reshape_from_footage(
    frames: Optional[List[int]] = None,
    rigidity: Optional[float] = None,
    keyframe: bool = True,
    fit_expressions: Optional[bool] = None,
    lock_symmetry: Optional[bool] = None,
    estimate_focal: Optional[bool] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[bool, float, str]:
    """1-Click FaceBuilder Auto-Reshape: 478-pt ONNX + Symmetric PCA + Sliding Contour + RBF."""
    from maya_geotracker import face_align, face_tracker

    state = state_mod.GeoTrackerState.instance()
    mesh = state.mesh_transform
    cam = state.camera_transform

    if not mesh or not cmds.objExists(mesh) or not cam or not cmds.objExists(cam):
        return False, 0.0, "Select a valid Target Mesh and Camera first."
    if not is_reshapable_mesh(mesh):
        return False, 0.0, "Auto-Reshape supports 'Head (VFX Clean)', 'Head (Google GNM)', and 'Face Mask (VFX Front)' presets."
    head_type = get_head_model_type(mesh)
    from maya_geotracker import gnm_model
    if head_type == "gnm":
        has_dense = gnm_model.is_glr_available()
    else:
        has_dense = _get_mp478_session() is not None
    if not has_dense and _get_pfld_net() is None:
        return False, 0.0, "Missing facial landmark models in assets/."

    img_plane = tracker.get_camera_image_plane(cam)
    if not img_plane:
        return False, 0.0, f"No Image Plane found on camera '{cam}'."

    use_sym = bool(getattr(state, "reshape_lock_symmetry", True)) if lock_symmetry is None else bool(lock_symmetry)
    use_focal = bool(getattr(state, "reshape_estimate_focal", False)) if estimate_focal is None else bool(estimate_focal)
    use_expr = bool(getattr(state, "reshape_fit_expressions", False)) if fit_expressions is None else bool(fit_expressions)

    cur_f = state.current_frame()
    target_frames = [int(f) for f in frames] if frames else [cur_f]

    V_neutral, basis = load_identity_basis(mesh)
    k_cnt = basis.shape[0]
    scale = camera_utils.get_mesh_scale(mesh)
    sym_map = get_symmetry_vert_map(mesh) if use_sym else None
    basis_eff = _symmetrize_pca_basis(basis, sym_map) if use_sym and sym_map is not None else basis

    dense_map = _get_mesh_dense_landmark_mapping(mesh) if has_dense else None
    use_dense_mp = dense_map is not None
    target_backend = str(dense_map.get("backend", "MP478")) if dense_map is not None else "MP478"

    exp_loaded = load_expression_basis(mesh) if use_expr else None
    exp_names: List[str] = []
    e_cnt = 0
    exp_basis = None
    if exp_loaded is not None:
        exp_names, exp_basis = exp_loaded
        e_cnt = len(exp_names)

    dist_coeffs = camera_utils.get_dist_coeffs(state.lens_k1, state.lens_k2)
    has_dist = dist_coeffs is not None
    k1 = float(dist_coeffs[0]) if has_dist else 0.0
    k2 = float(dist_coeffs[1]) if has_dist else 0.0
    obj_5_init = face_align._get_mesh_5_landmarks_3d(mesh) * scale
    existing_bs_list = face_tracker.find_blendshape_nodes(mesh)
    existing_bs = existing_bs_list[0] if existing_bs_list else None

    # 1. Collect raw detections across all target frames first (guarantees shape consistency)
    raw_dets = []
    for idx_f, f_num in enumerate(target_frames):
        if progress_cb:
            progress_cb(idx_f, len(target_frames) + 2, f"Detecting dense landmarks on F{f_num}...")
        img_path = tracker.resolve_image_path_for_frame(img_plane, f_num)
        if not img_path:
            continue
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        det = detect_dense_landmarks_with_crop(bgr, preferred_backend=target_backend) if use_dense_mp else None
        det_sigmas = None
        if det is None:
            det68 = detect_68_landmarks_2d(bgr)
            if det68 is None:
                continue
            _bbox, pts_img, lm5_2d = det68
            backend = "PFLD68"
        else:
            _bbox, pts_img, aux_arr, lm5_2d, backend = det
            if backend == "GLR729" and aux_arr is not None:
                det_sigmas = aux_arr
        img_h, img_w = bgr.shape[:2]
        raw_dets.append({
            "frame": f_num,
            "img_w": img_w,
            "img_h": img_h,
            "pts_img": pts_img,
            "sigmas": det_sigmas,
            "lm5_2d": lm5_2d,
            "backend": backend,
        })

    if not raw_dets:
        return False, 0.0, "No face detected in the selected frame(s) for Auto-Reshape."

    # In multi-frame mode, prefer >=2 high-confidence dense frames over mixing degraded profile PFLD fallbacks
    if len(target_frames) > 1 and dense_map is not None:
        dense_dets = [d for d in raw_dets if d["backend"] == target_backend]
        if len(dense_dets) >= 2:
            raw_dets = dense_dets

    # 2. Build unified 3D/2D landmark arrays matching all detected frames
    all_mp478 = (dense_map is not None) and all(d["backend"] == target_backend for d in raw_dets)
    backend_used = target_backend if all_mp478 else ("PFLD68" if all(d["backend"] == "PFLD68" for d in raw_dets) else f"{target_backend}+PFLD68")

    if all_mp478 and dense_map is not None:
        mp_idx = dense_map["mp_indices"]
        tv = dense_map["tri_verts"]
        tb = dense_map["tri_bary"]
        lm_w = dense_map["weights"].copy()
        is_contour = dense_map["is_contour"]
        is_inner_lip = dense_map["is_inner_lip"]
        contour_cands = dense_map["contour_cand_verts"]
        lm_ref_vids = tv[:, 0].astype(np.int32)

        if e_cnt == 0:
            lm_w = np.where(is_inner_lip, lm_w * 0.25, lm_w)

        p0_neu = (
            tb[:, 0:1] * V_neutral[tv[:, 0]]
            + tb[:, 1:2] * V_neutral[tv[:, 1]]
            + tb[:, 2:3] * V_neutral[tv[:, 2]]
        )
        p0_lm = p0_neu * scale
        d_lm = (
            tb[:, 0:1, None] * np.transpose(basis_eff[:, tv[:, 0], :], (1, 0, 2))
            + tb[:, 1:2, None] * np.transpose(basis_eff[:, tv[:, 1], :], (1, 0, 2))
            + tb[:, 2:3, None] * np.transpose(basis_eff[:, tv[:, 2], :], (1, 0, 2))
        ) * scale
        e_lm = None
        if e_cnt > 0 and exp_basis is not None:
            e_lm = (
                tb[:, 0:1, None] * np.transpose(exp_basis[:, tv[:, 0], :], (1, 0, 2))
                + tb[:, 1:2, None] * np.transpose(exp_basis[:, tv[:, 1], :], (1, 0, 2))
                + tb[:, 2:3, None] * np.transpose(exp_basis[:, tv[:, 2], :], (1, 0, 2))
            ) * scale
    else:
        lm_slots, mesh_vids = get_mesh_68_landmark_indices(mesh)
        if len(lm_slots) < 12:
            return False, 0.0, "Too few facial landmarks mapped on this mesh."
        p0_neu = V_neutral[mesh_vids]
        p0_lm = p0_neu * scale
        d_lm = np.transpose(basis_eff[:, mesh_vids, :] * scale, (1, 0, 2))
        e_lm = np.transpose(exp_basis[:, mesh_vids, :] * scale, (1, 0, 2)) if (e_cnt > 0 and exp_basis is not None) else None
        is_contour = np.array([s <= 16 for s in lm_slots], dtype=bool)
        is_inner_lip = np.array([s >= 60 for s in lm_slots], dtype=bool)
        lm_ref_vids = mesh_vids.astype(np.int32)
        contour_cands = dense_map["contour_cand_verts"] if dense_map is not None else np.empty((0,), dtype=np.int32)
        w_full = np.ones(68, dtype=np.float64)
        w_full[0:17] = 0.55
        w_full[36:60] = 1.30 if e_cnt > 0 else 1.20
        w_full[60:68] = 1.10 if e_cnt > 0 else 0.35
        lm_w = w_full[lm_slots]
        arch468 = _get_mp468_archive()
        mp_68_table = np.asarray(arch468["mp468_to_ibug68"], dtype=np.int32) if (arch468 is not None and "mp468_to_ibug68" in arch468) else None

    frame_obs = []
    for rd in raw_dets:
        f_num = rd["frame"]
        pts_img = rd["pts_img"]
        if all_mp478:
            obs_uv = pts_img[mp_idx]
        elif rd["backend"] == "MP478" and mp_68_table is not None:
            obs_uv = pts_img[mp_68_table[lm_slots]]
        else:
            obs_uv = pts_img[lm_slots]

        img_w_f = float(rd["img_w"])
        img_h_f = float(rd["img_h"])
        in_frame = (
            (obs_uv[:, 0] >= 2.0) & (obs_uv[:, 0] <= img_w_f - 2.0)
            & (obs_uv[:, 1] >= 2.0) & (obs_uv[:, 1] <= img_h_f - 2.0)
        )
        K_f = tracker.get_image_plate_intrinsics(cam, rd["img_w"], rd["img_h"])
        pnp_5 = face_align._solve_pnp_from_5_landmarks(obj_5_init, rd["lm5_2d"], K_f, dist_coeffs)
        R_0 = None
        t_0 = None
        if pnp_5 is not None:
            R_0, t_0, _err5 = pnp_5
        # For dense GLR-729 hockey_mask landmarks, refine pose init with all in-frame outer face pts
        if all_mp478 and target_backend == "GLR729" and int(np.sum(in_frame)) >= 16:
            try:
                if R_0 is not None and t_0 is not None:
                    rv_seed, _ = cv2.Rodrigues(R_0)
                    ok_g, rv_g, tv_g = cv2.solvePnP(
                        p0_lm[in_frame], obs_uv[in_frame], K_f, dist_coeffs,
                        rvec=rv_seed.copy(), tvec=t_0.reshape(3, 1).copy(),
                        useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                else:
                    ok_g, rv_g, tv_g = cv2.solvePnP(
                        p0_lm[in_frame], obs_uv[in_frame], K_f, dist_coeffs,
                        flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                if ok_g:
                    rv_g, tv_g = cv2.solvePnPRefineLM(
                        p0_lm[in_frame], obs_uv[in_frame], K_f, dist_coeffs, rv_g, tv_g
                    )
                    R_g, _ = cv2.Rodrigues(rv_g)
                    if float(tv_g[2, 0]) > 1e-2 and float((R_g @ np.array([0.0, 0.0, 1.0]))[2]) < -0.05:
                        R_0, t_0 = R_g, tv_g
            except cv2.error:
                pass
        if R_0 is None or t_0 is None:
            continue
        rv_0, _ = cv2.Rodrigues(R_0)
        alpha0 = _read_frame_expression_weights(existing_bs, exp_names, f_num) if e_cnt > 0 else np.empty(0, dtype=np.float64)
        obs_sig = rd["sigmas"][mp_idx] if (all_mp478 and rd.get("sigmas") is not None) else None
        if obs_sig is not None:
            obs_conf = np.where(in_frame, 1.0 / np.sqrt(1.0 + (obs_sig / 6.0) ** 2), 0.0)
        else:
            obs_conf = in_frame.astype(np.float64)
        frame_obs.append({
            "frame": f_num,
            "obs_uv": obs_uv,
            "in_frame": in_frame,
            "obs_conf": obs_conf,
            "K": K_f.copy(),
            "rvec0": rv_0.reshape(3),
            "tvec0": t_0.reshape(3),
            "alpha0": alpha0,
        })

    if not frame_obs:
        return False, 0.0, "No face pose could be initialized for Auto-Reshape."

    if progress_cb:
        progress_cb(len(target_frames), len(target_frames) + 2, f"Fitting FaceBuilder 3DMM ({backend_used}) across {len(frame_obs)} frame(s)...")

    rig_val = float(rigidity) if rigidity is not None else float(state.reshape_rigidity)
    # Keep PCA prior balanced even when user picks "PCA Only (12.0)" (which skips Elastic RBF)
    rig_pca = 3.5 if rig_val >= 10.0 else min(rig_val, 7.0)
    prior_mult = 4.5 if len(frame_obs) >= 2 else 6.5
    prior_w = rig_pca * math.sqrt(float(len(frame_obs)) * (float(len(p0_lm)) / 68.0)) * prior_mult
    mode_weights = 1.0 + 0.15 * (np.arange(k_cnt, dtype=np.float64) / float(max(1, k_cnt)))
    exp_prior_w = 6.5

    beta0 = np.zeros(k_cnt, dtype=np.float64)
    if state.identity_coeffs:
        n_copy = min(k_cnt, len(state.identity_coeffs))
        beta0[:n_copy] = np.clip(state.identity_coeffs[:n_copy], -3.0, 3.0)

    n_frames = len(frame_obs)
    if use_focal and n_frames < 2:
        # Jointly solving focal length + 30 PCA modes on a single frame is Z-depth degenerate
        use_focal = False
    pose_dim = n_frames * 6
    id_end = pose_dim + k_cnt
    expr_end = id_end + (n_frames * e_cnt)
    focal_idx = expr_end if use_focal else -1

    alpha_inits = [fd["alpha0"] for fd in frame_obs] if e_cnt > 0 else []
    extra_f = [np.array([1.0], dtype=np.float64)] if use_focal else []
    x0 = np.concatenate(
        [np.concatenate([fd["rvec0"], fd["tvec0"]]) for fd in frame_obs] + [beta0] + alpha_inits + extra_f
    )
    lb = np.full_like(x0, -np.inf)
    ub = np.full_like(x0, np.inf)
    lb[pose_dim:id_end] = -3.0
    ub[pose_dim:id_end] = 3.0
    if e_cnt > 0:
        lb[id_end:expr_end] = 0.0
        ub[id_end:expr_end] = 1.0
    if use_focal:
        lb[focal_idx] = 0.70
        ub[focal_idx] = 1.45
    focal_prior_w = 2.0

    # Per-frame landmark arrays (initialize visibility mask with in-frame + Pass-1 occlusion gating!)
    p0_per_f = np.broadcast_to(p0_lm[None, :, :], (n_frames, len(p0_lm), 3)).copy()
    d_per_f = np.broadcast_to(d_lm[None, :, :, :], (n_frames, len(p0_lm), k_cnt, 3)).copy()
    vis_mask = np.ones((n_frames, len(p0_lm)), dtype=bool)
    tris_mesh = _get_mesh_triangles_np(mesh)
    vn_neu_sc = _compute_smooth_vertex_normals(V_neutral * scale, tris_mesh) if len(tris_mesh) > 0 else None
    for m, fd in enumerate(frame_obs):
        if "in_frame" in fd:
            vis_mask[m] &= fd["in_frame"]
        if vn_neu_sc is not None and len(lm_ref_vids) == len(p0_lm):
            R_m0, _ = cv2.Rodrigues(fd["rvec0"].reshape(3, 1))
            t_m0 = fd["tvec0"].reshape(1, 3)
            fwd_cv0 = R_m0[:, 2]
            yaw_deg0 = float(np.degrees(np.arctan2(fwd_cv0[0], -fwd_cv0[2])))
            if abs(yaw_deg0) >= 20.0:
                lm_cv0 = (p0_lm @ R_m0.T) + t_m0
                lm_vdir0 = -lm_cv0 / np.maximum(np.linalg.norm(lm_cv0, axis=1, keepdims=True), 1e-6)
                ndotv0 = np.sum((vn_neu_sc[lm_ref_vids] @ R_m0.T) * lm_vdir0, axis=1)
                vis_mask[m, (~is_contour) & (ndotv0 < 0.05)] = False

    hidden_w_fac = 0.05 if target_backend == "GLR729" else 0.2

    def _run_pca_stage(x_init: np.ndarray, max_nfev: int):
        def residuals(params: np.ndarray) -> np.ndarray:
            beta = params[pose_dim:id_end]
            f_sc = float(params[focal_idx]) if use_focal else 1.0
            parts = []
            for m, fd in enumerate(frame_obs):
                rv = params[m * 6: m * 6 + 3]
                tv = params[m * 6 + 3: m * 6 + 6]
                R_m, _ = cv2.Rodrigues(rv.reshape(3, 1))
                P_lm = p0_per_f[m] + np.einsum("k,mkc->mc", beta, d_per_f[m])
                if e_cnt > 0 and e_lm is not None:
                    a_start = id_end + m * e_cnt
                    alpha_m = params[a_start: a_start + e_cnt]
                    P_lm = P_lm + np.einsum("e,mec->mc", alpha_m, e_lm)
                    parts.append(alpha_m * exp_prior_w)
                P_cv = (P_lm @ R_m.T) + tv.reshape(1, 3)
                z = np.maximum(P_cv[:, 2], 1e-4)
                xn = P_cv[:, 0] / z
                yn = P_cv[:, 1] / z
                if has_dist:
                    r2 = xn * xn + yn * yn
                    rad = 1.0 + k1 * r2 + k2 * r2 * r2
                    xn = xn * rad
                    yn = yn * rad
                K_m = fd["K"]
                u_hat = (K_m[0, 0] * f_sc) * xn + K_m[0, 2]
                v_hat = (K_m[1, 1] * f_sc) * yn + K_m[1, 2]
                obs = fd["obs_uv"]
                w_m = np.where(vis_mask[m], lm_w, lm_w * hidden_w_fac)
                if fd.get("obs_conf") is not None:
                    w_m = w_m * fd["obs_conf"]
                diff = np.empty(len(obs) * 2, dtype=np.float64)
                diff[0::2] = (u_hat - obs[:, 0]) * w_m
                diff[1::2] = (v_hat - obs[:, 1]) * w_m
                parts.append(diff)

            parts.append(beta * prior_w * mode_weights)
            if use_focal:
                parts.append(np.array([(f_sc - 1.0) * focal_prior_w], dtype=np.float64))
            return np.concatenate(parts)

        return least_squares(
            residuals,
            x_init,
            bounds=(lb, ub),
            method="trf",
            loss="soft_l1",
            f_scale=3.0 if backend_used in ("MP478", "GLR729") else 4.0,
            max_nfev=max_nfev,
        )

    # Pass 1: Initial global PCA (+ optional focal/expressions)
    sol = _run_pca_stage(x0, max_nfev=55 if (e_cnt > 0 or use_focal) else 45)
    beta_p1 = np.clip(sol.x[pose_dim:id_end], -3.0, 3.0)
    f_sc_p1 = float(np.clip(sol.x[focal_idx], 0.70, 1.45)) if use_focal else 1.0

    # Pass 2: Dynamic Sliding Occluding Contour + profile occlusion gating
    if len(contour_cands) >= 16 or n_frames > 1:
        V_p1 = V_neutral + np.tensordot(beta_p1, basis_eff, axes=(0, 0))
        rvecs_p1 = [sol.x[m * 6: m * 6 + 3].copy() for m in range(n_frames)]
        tvecs_p1 = [sol.x[m * 6 + 3: m * 6 + 6].copy() for m in range(n_frames)]
        K_p1 = []
        for fd in frame_obs:
            Kp = fd["K"].copy()
            Kp[0, 0] *= f_sc_p1
            Kp[1, 1] *= f_sc_p1
            K_p1.append(Kp)
        p0_per_f, d_per_f, vis_mask = _update_sliding_contour_targets(
            V_p1, V_neutral, basis_eff, scale, tris_mesh, contour_cands,
            p0_lm, d_lm, is_contour, frame_obs, rvecs_p1, tvecs_p1, K_p1, dist_coeffs,
            lm_ref_vids=lm_ref_vids,
        )
        for m, fd in enumerate(frame_obs):
            if fd.get("obs_conf") is not None:
                vis_mask[m] &= fd["obs_conf"] > 1e-4
        sol = _run_pca_stage(sol.x, max_nfev=35)

    state.push_undo()
    bind_pins_to_surface(mesh, state.pins)

    f_scale_solved = float(np.clip(sol.x[focal_idx], 0.70, 1.45)) if use_focal else 1.0
    if use_focal and abs(f_scale_solved - 1.0) > 1e-4:
        _apply_focal_scale_to_camera_and_rays(cam, f_scale_solved, state)
        for fd in frame_obs:
            fd["K"][0, 0] *= f_scale_solved
            fd["K"][1, 1] *= f_scale_solved

    beta_new = np.clip(sol.x[pose_dim:id_end], -3.0, 3.0)
    V_pca = V_neutral + np.tensordot(beta_new, basis_eff, axes=(0, 0))

    solved_alphas: List[np.ndarray] = []
    if e_cnt > 0:
        for m in range(n_frames):
            a_start = id_end + m * e_cnt
            solved_alphas.append(np.clip(sol.x[a_start: a_start + e_cnt], 0.0, 1.0))

    rvecs_sol = [sol.x[m * 6: m * 6 + 3].copy() for m in range(n_frames)]
    tvecs_sol = [sol.x[m * 6 + 3: m * 6 + 6].copy() for m in range(n_frames)]
    K_sol = [fd["K"] for fd in frame_obs]

    # Pass 3: Symmetric Local Elastic RBF Polish (curated clean landmarks)
    if progress_cb:
        progress_cb(len(target_frames) + 1, len(target_frames) + 2, "Refining symmetric local surface fit...")

    rbf_obs_list = []
    ctrl_candidates = []
    # Filter clean well-aligned landmarks for RBF polish (reject hairline/occluded outliers)
    for m, fd in enumerate(frame_obs):
        rv = rvecs_sol[m].reshape(3, 1)
        tv = tvecs_sol[m].reshape(3, 1)
        P_m = p0_per_f[m] + np.einsum("k,mkc->mc", beta_new, d_per_f[m])
        if e_cnt > 0 and e_lm is not None:
            P_expr_m = np.einsum("e,mec->mc", solved_alphas[m], e_lm)
        else:
            P_expr_m = np.zeros_like(P_m)
        proj, _ = cv2.projectPoints(P_m + P_expr_m, rv, tv, fd["K"], dist_coeffs)
        errs_m = np.linalg.norm(proj.reshape(-1, 2) - fd["obs_uv"], axis=1)
        med_e = max(2.0, float(np.median(errs_m)))
        clean_m = vis_mask[m] & (errs_m <= 2.5 * med_e)
        if e_cnt == 0:
            clean_m &= (~is_inner_lip)
        if int(np.sum(clean_m)) < 12:
            continue

        pts_base_u = (P_m[clean_m]) / np.maximum(scale, 1e-6)
        rbf_obs_list.append({
            "frame_idx": m,
            "pts_neu": p0_neu[clean_m],
            "pts_base_unscaled": pts_base_u,
            "pts_expr_scaled": P_expr_m[clean_m],
            "obs_uv": fd["obs_uv"][clean_m],
            "weights": lm_w[clean_m] * 0.65,
        })
        if len(ctrl_candidates) == 0:
            # Prefer high-weight anatomical control centers (nose, eyes, brows, outer lips, cheekbones)
            order = np.argsort(-lm_w[clean_m])
            ctrl_candidates = p0_neu[clean_m][order]

    ctrl_arr = np.asarray(ctrl_candidates, dtype=np.float64) if len(ctrl_candidates) > 0 else np.empty((0, 3), dtype=np.float64)
    face_h = _get_face_height(mesh, V_neutral)
    local_handles = _solve_local_elastic_rbf(
        V_neutral,
        V_pca,
        scale,
        frame_obs,
        rvecs_sol,
        tvecs_sol,
        K_sol,
        dist_coeffs,
        ctrl_arr,
        rbf_obs_list,
        rigidity=max(rig_val, 2.5) if rig_val < 10.0 else rig_val,
        lock_symmetry=use_sym,
        n_iters=2,
        is_auto=True,
        face_h=face_h,
    )

    state.identity_coeffs = [float(v) for v in beta_new]
    state.local_reshape_handles = local_handles
    apply_face_shape(mesh, state.identity_coeffs, local_handles=local_handles, lock_symmetry=use_sym, update_pins=False)

    max_alpha = float(max((float(np.max(a)) for a in solved_alphas), default=0.0))
    bs_node_active = existing_bs
    if e_cnt > 0 and (existing_bs is not None or max_alpha > 0.05):
        bs_node_active = _ensure_blendshape_node(mesh)

    apply_m = 0
    for m, fd in enumerate(frame_obs):
        if fd["frame"] == cur_f:
            apply_m = m
            break
    fd_apply = frame_obs[apply_m]
    do_key = bool(keyframe or state.auto_keyframe)

    if e_cnt > 0 and bs_node_active:
        if do_key and n_frames > 1:
            for m, fd in enumerate(frame_obs):
                if fd["frame"] != state.current_frame():
                    cmds.currentTime(fd["frame"], edit=True)
                _apply_frame_expression_weights(bs_node_active, exp_names, solved_alphas[m], fd["frame"], True)
        if fd_apply["frame"] != state.current_frame():
            cmds.currentTime(fd_apply["frame"], edit=True)
        _apply_frame_expression_weights(bs_node_active, exp_names, solved_alphas[apply_m], fd_apply["frame"], do_key)

    rv_a = rvecs_sol[apply_m]
    tv_a = tvecs_sol[apply_m].reshape(3, 1)
    R_a, _ = cv2.Rodrigues(rv_a.reshape(3, 1))
    if fd_apply["frame"] != state.current_frame():
        cmds.currentTime(fd_apply["frame"], edit=True)
    animated_node = camera_utils.apply_cv_pose(mesh, cam, R_a, tv_a, track_mode=state.track_mode)
    if do_key:
        cmds.setKeyframe(animated_node, attribute=["tx", "ty", "tz", "rx", "ry", "rz"])
    if state.current_frame() != cur_f:
        cmds.currentTime(cur_f, edit=True)

    sync_pins_to_evaluated_mesh(mesh)

    # Measure unweighted mean pixel error across sampled frames on final deformed surface
    delta_loc_lm = eval_local_rbf_deltas(p0_neu, local_handles, max_disp=0.10 * face_h) * scale
    all_errs: List[float] = []
    for m, fd in enumerate(frame_obs):
        P_final = p0_per_f[m] + np.einsum("k,mkc->mc", beta_new, d_per_f[m]) + delta_loc_lm
        if e_cnt > 0 and e_lm is not None:
            P_final = P_final + np.einsum("e,mec->mc", solved_alphas[m], e_lm)
        rv_m = rvecs_sol[m].reshape(3, 1)
        tv_m = tvecs_sol[m].reshape(3, 1)
        proj, _ = cv2.projectPoints(P_final, rv_m, tv_m, fd["K"], dist_coeffs)
        errs = np.linalg.norm(proj.reshape(-1, 2) - fd["obs_uv"], axis=1)
        all_errs.extend(errs[vis_mask[m]].tolist())

    mean_err = float(np.mean(all_errs)) if all_errs else 0.0
    beta_norm = float(np.linalg.norm(beta_new))
    expr_summary = _format_top_expressions(exp_names, solved_alphas[apply_m]) if solved_alphas else ""
    expr_suffix = f" | Expr: {expr_summary}" if expr_summary else ""
    fl_suffix = ""
    if use_focal:
        cam_shapes = cmds.listRelatives(cam, shapes=True, type="camera") or []
        if cam_shapes:
            fl_now = float(cmds.getAttr(f"{cam_shapes[0]}.focalLength"))
            fl_suffix = f" | FL: {fl_now:.1f}mm"
    el_suffix = f" + {len(local_handles)} RBF" if local_handles else ""

    if progress_cb:
        progress_cb(len(target_frames) + 2, len(target_frames) + 2, "Auto-Reshape done!")
    try:
        omui2.M3dView.active3dView().refresh(False, True)
    except Exception:
        pass

    msg = (
        f"Auto-Reshaped '{mesh}' ({backend_used}, {len(frame_obs)}f, {len(p0_neu)} pts{el_suffix}) | "
        f"Err: {mean_err:.1f} px | ||b||={beta_norm:.2f}{fl_suffix}{expr_suffix}"
    )
    state.last_status = msg
    state.save_to_scene()
    state.notify()
    return True, mean_err, msg
