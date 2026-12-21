"""Google GNM v4 (OpenXR Head + GLR-Small 729 Landmarks) integration for Maya GeoTracker.

Assets (Apache 2.0) live in `<tool_root>/assets/gnm/`:
  - `gnm_openxr_head.npz`          (~33.6 MB) 17,821-vert quad head + 126 ID + 68 OpenXR blendshapes
  - `glr_head_small.tflite`        (~33.4 MB) ViT Edge XXS 729-point dense landmark regressor
  - `glr_head_small_metadata.json` (~75 KB)   ROI spec + 729 canonical GNM vertex indices
  - `head_sparse_68.txt`                      68 iBUG barycentric landmark definitions
  - `GNM_LICENSE.txt`                         Apache 2.0 license

Uses Maya's NumPy for the parametric model and `ai_edge_litert.interpreter.Interpreter`
(installed in `vendor/`) for GLR-Small inference.
"""

import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2
import maya.cmds as cmds
import maya.api.OpenMaya as om2

from maya_geotracker import mesh_presets


GNM_PRESET_ID = "gnm_openxr_head"
GNM_CLEAN_HEAD_PRESET_ID = "gnm_openxr_head_clean"
GNM_FACE_MASK_PRESET_ID = "gnm_openxr_face_mask"
GNM_PRESET_IDS = frozenset({GNM_PRESET_ID, GNM_CLEAN_HEAD_PRESET_ID, GNM_FACE_MASK_PRESET_ID})
GNM_METRIC_TO_CM = 100.0

GNM_ASSETS_DIR = os.path.join(mesh_presets.ASSETS_DIR, "gnm")
GNM_HEAD_NPZ = os.path.join(GNM_ASSETS_DIR, "gnm_openxr_head.npz")
GNM_GLR_TFLITE = os.path.join(GNM_ASSETS_DIR, "glr_head_small.tflite")
GNM_GLR_META_JSON = os.path.join(GNM_ASSETS_DIR, "glr_head_small_metadata.json")
GNM_LM68_TXT = os.path.join(GNM_ASSETS_DIR, "head_sparse_68.txt")

# Module-level caches
_GNM_ARCHIVE_CACHE: Optional[dict] = None
_GNM_LM68_CACHE: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
_GNM_DENSE_MAP_CACHE: Optional[dict] = None
_GLR_INTERP_CACHE = None
_GLR_META_CACHE: Optional[dict] = None
_GLR_IO_CACHE: Optional[Tuple[int, int, int]] = None

# Core facial subset of the 68 OpenXR blendshapes used during Reshape Face fitting
_GNM_CORE_RESHAPE_EXPRS = frozenset({
    "jaw_drop",
    "lip_corner_puller_l", "lip_corner_puller_r",
    "lip_corner_depressor_l", "lip_corner_depressor_r",
    "lip_funneler_lb", "lip_funneler_lt", "lip_funneler_rb", "lip_funneler_rt",
    "lip_pucker_l", "lip_pucker_r",
    "upper_lip_raiser_l", "upper_lip_raiser_r",
    "lower_lip_depressor_l", "lower_lip_depressor_r",
    "nose_wrinkler_l", "nose_wrinkler_r",
    "inner_brow_raiser_l", "inner_brow_raiser_r",
    "outer_brow_raiser_l", "outer_brow_raiser_r",
    "brow_lowerer_l", "brow_lowerer_r",
    "eyes_closed_l", "eyes_closed_r",
    "lid_tightener_l", "lid_tightener_r",
    "cheek_raiser_l", "cheek_raiser_r",
})


def _ensure_vendor_path() -> None:
    vendor_dir = os.path.join(mesh_presets.ROOT_DIR, "vendor")
    if os.path.isdir(vendor_dir) and vendor_dir not in sys.path:
        sys.path.insert(0, vendor_dir)


def is_gnm_available() -> bool:
    """Return True if `gnm_openxr_head.npz` is present on disk."""
    return os.path.isfile(GNM_HEAD_NPZ)


def is_glr_available() -> bool:
    """Return True if GLR-Small `.tflite` and `metadata.json` are present on disk."""
    return os.path.isfile(GNM_GLR_TFLITE) and os.path.isfile(GNM_GLR_META_JSON)


def _get_editable_vert_count(mesh_transform: str) -> int:
    shapes = cmds.listRelatives(mesh_transform, shapes=True, type="mesh", fullPath=True) or []
    if not shapes:
        return 0
    target_shape = shapes[0]
    for s in shapes:
        if cmds.getAttr(f"{s}.intermediateObject"):
            if cmds.listConnections(s, source=False, destination=True):
                target_shape = s
                break
    else:
        for s in shapes:
            if not cmds.getAttr(f"{s}.intermediateObject"):
                target_shape = s
                break
    sel = om2.MSelectionList()
    sel.add(target_shape)
    return int(om2.MFnMesh(sel.getDagPath(0)).numVertices)


def _get_gnm_mesh_vmap(mesh_transform: Optional[str]) -> Optional[np.ndarray]:
    """Return subset source vertex map `(N_sub,)` into the 17,821-vert full GNM head, or None."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return None
    if not cmds.attributeQuery(mesh_presets.SOURCE_VERT_MAP_ATTR, node=mesh_transform, exists=True):
        return None
    try:
        raw = cmds.getAttr(f"{mesh_transform}.{mesh_presets.SOURCE_VERT_MAP_ATTR}") or ""
        vmap = json.loads(raw)
        n_v = _get_editable_vert_count(mesh_transform)
        if (
            isinstance(vmap, list)
            and len(vmap) == n_v
            and n_v > 0
            and max(int(v) for v in vmap) < 17821
            and min(int(v) for v in vmap) >= 0
        ):
            return np.asarray(vmap, dtype=np.int32)
    except Exception:
        return None
    return None


def _subset_neutral_and_shift(nv_full: np.ndarray, vmap: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Slice `nv_full[vmap]` and re-center bbox midpoint at local origin, returning `(centered, shift)`."""
    sub = nv_full[vmap].copy()
    shift = 0.5 * (sub.min(axis=0) + sub.max(axis=0))
    return sub - shift.reshape(1, 3), shift


def is_gnm_mesh(mesh_transform: str) -> bool:
    """Return True if `mesh_transform` matches any Google GNM OpenXR Head / Clean Head / Face Mask preset."""
    if not mesh_transform or not cmds.objExists(mesh_transform) or not is_gnm_available():
        return False
    preset_id = ""
    if cmds.attributeQuery(mesh_presets.PRESET_ID_ATTR, node=mesh_transform, exists=True):
        try:
            preset_id = str(cmds.getAttr(f"{mesh_transform}.{mesh_presets.PRESET_ID_ATTR}") or "")
        except Exception:
            preset_id = ""
    if preset_id not in GNM_PRESET_IDS:
        return False
    try:
        n_v = _get_editable_vert_count(mesh_transform)
    except Exception:
        return False
    if preset_id == GNM_PRESET_ID:
        return n_v == 17821
    return _get_gnm_mesh_vmap(mesh_transform) is not None


def _load_gnm_archive() -> dict:
    """Load and cache `gnm_openxr_head.npz` converted to centered Maya cm space (+Y up, +Z front)."""
    global _GNM_ARCHIVE_CACHE
    if _GNM_ARCHIVE_CACHE is not None:
        return _GNM_ARCHIVE_CACHE
    if not is_gnm_available():
        raise RuntimeError(f"Missing Google GNM OpenXR Head archive: {GNM_HEAD_NPZ}")

    with np.load(GNM_HEAD_NPZ, allow_pickle=False) as d:
        raw_v = np.asarray(d["template_vertex_positions"], dtype=np.float64)
        center_m = 0.5 * (raw_v.min(axis=0) + raw_v.max(axis=0))
        v_cm = (raw_v - center_m.reshape(1, 3)) * GNM_METRIC_TO_CM

        id_names = [str(x) for x in d["identity_names"].tolist()]
        id_basis = np.asarray(d["vertex_identity_basis"], dtype=np.float64) * GNM_METRIC_TO_CM

        exp_names = [str(x) for x in d["expression_names"].tolist()]
        exp_basis = np.asarray(d["expression_basis"], dtype=np.float64) * GNM_METRIC_TO_CM

        vg_names = [str(x) for x in d["vertex_group_names"].tolist()]
        vg_arr = np.asarray(d["vertex_groups"], dtype=np.float32)
        vg_map = {n: (vg_arr[i] > 0.5) for i, n in enumerate(vg_names)}

        quads = np.asarray(d["quads"], dtype=np.int32)
        quad_uvs = np.asarray(d["quad_uvs"], dtype=np.float32)
        mirror_idx = np.asarray(d["mirror_indices"], dtype=np.int32)

    head_id_indices = [i for i, n in enumerate(id_names) if n.startswith("head_")]
    if not head_id_indices:
        head_id_indices = list(range(len(id_names)))

    skin_mask = vg_map.get("skin", np.ones(len(v_cm), dtype=bool)).copy()
    skin_ext_mask = vg_map.get("skin_exterior", skin_mask).copy()
    internal_mask = np.zeros(len(v_cm), dtype=bool)
    for k in ("eyes", "teeth", "gums", "tongue", "mouth_sock", "upper_teeth_and_gums", "lower_teeth_and_gums"):
        if k in vg_map:
            internal_mask |= vg_map[k]

    _GNM_ARCHIVE_CACHE = {
        "neutral_verts": v_cm,
        "center_m": center_m,
        "identity_names": id_names,
        "identity_basis_all": id_basis,
        "identity_basis_head": id_basis[head_id_indices],
        "expression_names": exp_names,
        "expression_basis": exp_basis,
        "vg_map": vg_map,
        "skin_mask": skin_mask,
        "skin_exterior_mask": skin_ext_mask,
        "internal_mask": internal_mask,
        "quads": quads,
        "quad_uvs": quad_uvs,
        "mirror_indices": mirror_idx,
    }
    return _GNM_ARCHIVE_CACHE


def load_gnm_identity_basis(
    head_only: bool = True,
    max_modes: Optional[int] = 45,
    mesh_transform: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(V_neutral (N, 3), id_deltas (K, N, 3))` in Maya cm space (subset-aware)."""
    arch = _load_gnm_archive()
    nv = arch["neutral_verts"]
    basis = arch["identity_basis_head"] if head_only else arch["identity_basis_all"]
    if head_only and max_modes is not None and max_modes > 0:
        basis = basis[:int(max_modes)]
    vmap = _get_gnm_mesh_vmap(mesh_transform)
    if vmap is not None:
        sub_nv, _shift = _subset_neutral_and_shift(nv, vmap)
        return sub_nv, basis[:, vmap, :].copy()
    return nv.copy(), basis.copy()


def get_gnm_face_height() -> float:
    """Return facial Y-span (cm) on GNM's `hockey_mask` vertex group (~17.76 cm)."""
    arch = _load_gnm_archive()
    hm = arch["vg_map"].get("hockey_mask")
    nv = arch["neutral_verts"]
    if hm is not None and np.any(hm):
        pts_y = nv[hm, 1]
        span = float(pts_y.max() - pts_y.min())
        if span > 1.0:
            return span
    return 17.8


def load_gnm_expression_basis(
    core_only: bool = False,
    mesh_transform: Optional[str] = None,
) -> Tuple[List[str], np.ndarray]:
    """Return `(target_names, exp_deltas (E, N, 3))` in Maya cm space (subset-aware)."""
    arch = _load_gnm_archive()
    names = list(arch["expression_names"])
    deltas = arch["expression_basis"]
    vmap = _get_gnm_mesh_vmap(mesh_transform)
    if vmap is not None:
        deltas = deltas[:, vmap, :]
        # Drop zero-delta internal targets (e.g., tongue shapes on Head Clean / Face Mask)
        max_norms = np.max(np.linalg.norm(deltas, axis=2), axis=1)
        active = [i for i, mn in enumerate(max_norms) if float(mn) >= 1e-4]
        names = [names[i] for i in active]
        deltas = deltas[active]
    if core_only:
        keep = [i for i, n in enumerate(names) if n in _GNM_CORE_RESHAPE_EXPRS]
        if len(keep) >= 8:
            return [names[i] for i in keep], deltas[keep].copy()
    return names, deltas.copy()


def get_gnm_mirror_map(mesh_transform: Optional[str] = None) -> np.ndarray:
    """Return `(N,)` left-right symmetry vertex index map (subset-aware)."""
    full_sym = _load_gnm_archive()["mirror_indices"]
    vmap = _get_gnm_mesh_vmap(mesh_transform)
    if vmap is not None:
        orig_to_sub = {int(ov): i for i, ov in enumerate(vmap.tolist())}
        return np.array([orig_to_sub.get(int(full_sym[int(ov)]), i) for i, ov in enumerate(vmap.tolist())], dtype=np.int32)
    return full_sym.copy()


def get_gnm_skin_mask(mesh_transform: Optional[str] = None) -> np.ndarray:
    """Return boolean `(N,)` mask for outer head/face/neck skin vertices."""
    arr = _load_gnm_archive()["skin_mask"]
    vmap = _get_gnm_mesh_vmap(mesh_transform)
    return arr[vmap].copy() if vmap is not None else arr.copy()


def get_gnm_internal_mask(mesh_transform: Optional[str] = None) -> np.ndarray:
    """Return boolean `(N,)` mask for eyeballs, teeth, gums, tongue & mouth_sock."""
    arr = _load_gnm_archive()["internal_mask"]
    vmap = _get_gnm_mesh_vmap(mesh_transform)
    return arr[vmap].copy() if vmap is not None else arr.copy()


def get_gnm_vertex_group(name: str, mesh_transform: Optional[str] = None) -> Optional[np.ndarray]:
    """Return boolean `(N,)` vertex group mask from `gnm_openxr_head.npz` (subset-aware)."""
    vg_map = _load_gnm_archive()["vg_map"]
    arr = vg_map.get(name)
    if arr is None:
        return None
    vmap = _get_gnm_mesh_vmap(mesh_transform)
    return arr[vmap].copy() if vmap is not None else arr.copy()


def get_gnm_68_landmarks(
    mesh_transform: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse `head_sparse_68.txt` -> `(slots, dom_vids, tri_verts (M,3), tri_bary (M,3))` (subset-aware)."""
    global _GNM_LM68_CACHE
    if _GNM_LM68_CACHE is None:
        if not os.path.isfile(GNM_LM68_TXT):
            raise RuntimeError(f"Missing GNM 68-landmark map: {GNM_LM68_TXT}")

        tri_v = []
        tri_b = []
        with open(GNM_LM68_TXT, "r", encoding="utf-8") as fh:
            for line in fh:
                toks = line.strip().split()
                if len(toks) != 6:
                    continue
                v0, w0, v1, w1, v2, w2 = (
                    int(toks[0]), float(toks[1]),
                    int(toks[2]), float(toks[3]),
                    int(toks[4]), float(toks[5]),
                )
                s = max(1e-8, w0 + w1 + w2)
                tri_v.append([v0, v1, v2])
                tri_b.append([w0 / s, w1 / s, w2 / s])

        tri_verts = np.asarray(tri_v, dtype=np.int32)
        tri_bary = np.asarray(tri_b, dtype=np.float64)
        slots = np.arange(len(tri_verts), dtype=np.int32)
        dom_cols = np.argmax(tri_bary, axis=1)
        dom_vids = tri_verts[np.arange(len(tri_verts)), dom_cols].astype(np.int32)
        _GNM_LM68_CACHE = (slots, dom_vids, tri_verts, tri_bary)

    slots, dom_vids, tri_verts, tri_bary = _GNM_LM68_CACHE
    vmap = _get_gnm_mesh_vmap(mesh_transform)
    if vmap is None:
        return slots, dom_vids, tri_verts, tri_bary

    orig_to_sub = {int(ov): i for i, ov in enumerate(vmap.tolist())}
    kept_slots = []
    kept_dom = []
    kept_tv = []
    kept_tb = []
    for sl, row, bar, dv in zip(slots, tri_verts, tri_bary, dom_vids):
        s0 = orig_to_sub.get(int(row[0]))
        s1 = orig_to_sub.get(int(row[1]))
        s2 = orig_to_sub.get(int(row[2]))
        if s0 is None or s1 is None or s2 is None:
            continue
        kept_slots.append(int(sl))
        kept_tv.append([s0, s1, s2])
        kept_tb.append(bar)
        kept_dom.append(orig_to_sub[int(dv)])
    return (
        np.asarray(kept_slots, dtype=np.int32),
        np.asarray(kept_dom, dtype=np.int32),
        np.asarray(kept_tv, dtype=np.int32),
        np.asarray(kept_tb, dtype=np.float64),
    )


def get_gnm_5_landmarks_3d(mesh_transform: Optional[str] = None) -> np.ndarray:
    """Return `(5, 3)` local Maya cm 3D coordinates `[r_eye, l_eye, nose, r_mouth, l_mouth]` (subset-aware)."""
    arch = _load_gnm_archive()
    nv = arch["neutral_verts"]
    _slots, _dom, tv, tb = get_gnm_68_landmarks(mesh_transform=None)
    lm68 = (
        tb[:, 0:1] * nv[tv[:, 0]]
        + tb[:, 1:2] * nv[tv[:, 1]]
        + tb[:, 2:3] * nv[tv[:, 2]]
    )
    eye_a = np.mean(lm68[36:42], axis=0)
    eye_b = np.mean(lm68[42:48], axis=0)
    if eye_a[0] > eye_b[0]:
        eye_a, eye_b = eye_b, eye_a
    nose = lm68[30].copy()
    m_a = lm68[48].copy()
    m_b = lm68[54].copy()
    if m_a[0] > m_b[0]:
        m_a, m_b = m_b, m_a
    lm5 = np.stack([eye_a, eye_b, nose, m_a, m_b], axis=0)
    vmap = _get_gnm_mesh_vmap(mesh_transform)
    if vmap is not None:
        _sub_nv, shift = _subset_neutral_and_shift(nv, vmap)
        lm5 = lm5 - shift.reshape(1, 3)
    return lm5


def _load_glr_metadata() -> dict:
    global _GLR_META_CACHE
    if _GLR_META_CACHE is not None:
        return _GLR_META_CACHE
    with open(GNM_GLR_META_JSON, "r", encoding="utf-8") as fh:
        _GLR_META_CACHE = json.load(fh)
    return _GLR_META_CACHE


def get_gnm_dense_landmark_mapping(mesh_transform: Optional[str] = None) -> Optional[dict]:
    """Return GLR-729 outer-face landmark mapping matching GeoTracker's `dense_map` dict schema."""
    global _GNM_DENSE_MAP_CACHE
    if _GNM_DENSE_MAP_CACHE is None:
        if not is_gnm_available() or not is_glr_available():
            return None

        arch = _load_gnm_archive()
        vg_map = arch["vg_map"]
        meta = _load_glr_metadata()
        lm_vids_all = np.asarray(meta["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"], dtype=np.int32)

        # Keep only outer facial skin landmarks inside `hockey_mask` (excludes tongue, eyeballs, teeth,
        # gums, mouth_sock, ears, crown/hair, back-of-head, and lower neck/shoulders).
        nv = arch["neutral_verts"]
        hm_v = vg_map.get("hockey_mask", arch["skin_exterior_mask"])
        keep_mask = hm_v[lm_vids_all] & arch["skin_exterior_mask"][lm_vids_all] & (~arch["internal_mask"][lm_vids_all])
        keep_slots = np.where(keep_mask)[0].astype(np.int32)
        keep_vids = lm_vids_all[keep_slots]

        n_k = len(keep_vids)
        tri_verts = np.repeat(keep_vids[:, None], 3, axis=1).astype(np.int32)
        tri_bary = np.zeros((n_k, 3), dtype=np.float64)
        tri_bary[:, 0] = 1.0

        # Semantic classification using GNM's built-in anatomical vertex groups
        orbital_v = (
            vg_map.get("left_orbital_region", np.zeros(len(nv), dtype=bool))
            | vg_map.get("right_orbital_region", np.zeros(len(nv), dtype=bool))
        )
        brow_v = (
            vg_map.get("left_brow_region", np.zeros(len(nv), dtype=bool))
            | vg_map.get("right_brow_region", np.zeros(len(nv), dtype=bool))
        )
        lip_v = (
            vg_map.get("upper_lip", np.zeros(len(nv), dtype=bool))
            | vg_map.get("lower_lip", np.zeros(len(nv), dtype=bool))
        )
        mouth_sock_v = vg_map.get("mouth_sock", np.zeros(len(nv), dtype=bool))
        parotid_v = (
            vg_map.get("left_parotid_region", np.zeros(len(nv), dtype=bool))
            | vg_map.get("right_parotid_region", np.zeros(len(nv), dtype=bool))
            | vg_map.get("chin_region", np.zeros(len(nv), dtype=bool))
        )
        nose_v = vg_map.get("nose_region", np.zeros(len(nv), dtype=bool))

        is_inner_lip = mouth_sock_v[keep_vids]
        is_expr_sens = (orbital_v | brow_v | lip_v)[keep_vids]
        is_contour = parotid_v[keep_vids] | (np.abs(nv[keep_vids, 0]) > 5.8)

        weights = np.ones(n_k, dtype=np.float64)
        weights[nose_v[keep_vids]] = 1.6
        weights[orbital_v[keep_vids]] = 1.35
        weights[lip_v[keep_vids]] = 1.30
        weights[brow_v[keep_vids]] = 1.15
        weights[is_contour] = 0.55
        weights[is_inner_lip] = 0.45

        valid_k = weights > 1e-4
        contour_cands = np.where(hm_v & arch["skin_exterior_mask"])[0].astype(np.int32)

        _GNM_DENSE_MAP_CACHE = {
            "backend": "GLR729",
            "mp_indices": keep_slots[valid_k],
            "tri_verts": tri_verts[valid_k],
            "tri_bary": tri_bary[valid_k],
            "weights": weights[valid_k],
            "is_contour": is_contour[valid_k],
            "is_inner_lip": is_inner_lip[valid_k],
            "is_expr_sens": is_expr_sens[valid_k],
            "contour_cand_verts": contour_cands,
        }

    base = _GNM_DENSE_MAP_CACHE
    vmap = _get_gnm_mesh_vmap(mesh_transform)
    if vmap is None:
        return base

    orig_to_sub = {int(ov): i for i, ov in enumerate(vmap.tolist())}
    keep_rows = []
    sub_tv = []
    for i, row in enumerate(base["tri_verts"]):
        s0 = orig_to_sub.get(int(row[0]))
        s1 = orig_to_sub.get(int(row[1]))
        s2 = orig_to_sub.get(int(row[2]))
        if s0 is None or s1 is None or s2 is None:
            continue
        keep_rows.append(i)
        sub_tv.append([s0, s1, s2])
    if len(keep_rows) < 16:
        return None
    idx_arr = np.asarray(keep_rows, dtype=np.int32)
    cands_sub = np.asarray(
        [orig_to_sub[int(v)] for v in base["contour_cand_verts"].tolist() if int(v) in orig_to_sub],
        dtype=np.int32,
    )
    return {
        "backend": "GLR729",
        "mp_indices": base["mp_indices"][idx_arr],
        "tri_verts": np.asarray(sub_tv, dtype=np.int32),
        "tri_bary": base["tri_bary"][idx_arr],
        "weights": base["weights"][idx_arr],
        "is_contour": base["is_contour"][idx_arr],
        "is_inner_lip": base["is_inner_lip"][idx_arr],
        "is_expr_sens": base["is_expr_sens"][idx_arr],
        "contour_cand_verts": cands_sub,
    }


def _create_gnm_subset_mesh(vg_name: str, preset_id: str, name: str) -> str:
    """Create a clean centered quad mesh from a Google GNM vertex group with exact UVs & vert map."""
    arch = _load_gnm_archive()
    vg_mask = arch["vg_map"].get(vg_name)
    if vg_mask is None:
        raise RuntimeError(f"Missing GNM vertex group: {vg_name}")

    nv_full = arch["neutral_verts"]
    quads_full = arch["quads"]
    quad_uvs_full = arch["quad_uvs"]

    q_keep = np.all(vg_mask[quads_full], axis=1)
    sub_quads = quads_full[q_keep]
    sub_quad_uvs = quad_uvs_full[q_keep] if len(quad_uvs_full) == len(quads_full) else np.empty((0, 4, 2), dtype=np.float32)

    vmap = np.unique(sub_quads).astype(np.int32)
    remapped_quads = np.searchsorted(vmap, sub_quads).astype(np.int32)
    sub_verts, _shift = _subset_neutral_and_shift(nv_full, vmap)

    m_pts = om2.MPointArray([om2.MPoint(float(p[0]), float(p[1]), float(p[2])) for p in sub_verts])
    poly_counts = om2.MIntArray([4] * len(remapped_quads))
    poly_connects = om2.MIntArray(remapped_quads.ravel().tolist())

    fn_mesh = om2.MFnMesh()
    obj = fn_mesh.create(m_pts, poly_counts, poly_connects)
    dag = om2.MDagPath.getAPathTo(obj)
    xform_name = cmds.rename(dag.partialPathName(), name)

    if len(sub_quad_uvs) == len(remapped_quads):
        uv_flat = sub_quad_uvs.reshape(-1, 2)
        n_uv = len(uv_flat)
        fn_mesh.setUVs(
            om2.MFloatArray(uv_flat[:, 0].astype(np.float32).tolist()),
            om2.MFloatArray(uv_flat[:, 1].astype(np.float32).tolist()),
        )
        fn_mesh.assignUVs(om2.MIntArray([4] * len(remapped_quads)), om2.MIntArray(list(range(n_uv))))

    mesh_presets._set_string_attr(xform_name, mesh_presets.PRESET_ID_ATTR, preset_id)
    mesh_presets._set_string_attr(xform_name, mesh_presets.SOURCE_VERT_MAP_ATTR, json.dumps(vmap.tolist()))
    try:
        cmds.sets(xform_name, edit=True, forceElement="initialShadingGroup")
    except Exception:
        pass
    try:
        cmds.polySoftEdge(xform_name, angle=65.0, constructionHistory=False)
    except Exception:
        pass
    return xform_name


def create_gnm_clean_head_mesh(name: str = "geoTrack_GNMHeadClean") -> str:
    """Create the 11,460-vert exterior quad Google GNM Head (no eyeballs, eye sockets, mouth cavity, teeth, or tongue)."""
    return _create_gnm_subset_mesh("skin_exterior", GNM_CLEAN_HEAD_PRESET_ID, name)


def create_gnm_face_mask_mesh(name: str = "geoTrack_GNMFaceMask") -> str:
    """Create the 4,592-vert front quad Google GNM Face Mask (`hockey_mask` outer face shell)."""
    return _create_gnm_subset_mesh("hockey_mask", GNM_FACE_MASK_PRESET_ID, name)


def create_gnm_head_mesh(name: str = "geoTrack_GNMHead") -> str:
    """Create the 17,821-vert quad Google GNM OpenXR Head mesh directly via OpenMaya API 2.0."""
    arch = _load_gnm_archive()
    verts = arch["neutral_verts"]
    quads = arch["quads"]
    quad_uvs = arch["quad_uvs"]

    m_pts = om2.MPointArray([om2.MPoint(float(p[0]), float(p[1]), float(p[2])) for p in verts])
    poly_counts = om2.MIntArray([4] * len(quads))
    poly_connects = om2.MIntArray(quads.ravel().astype(np.int32).tolist())

    fn_mesh = om2.MFnMesh()
    obj = fn_mesh.create(m_pts, poly_counts, poly_connects)
    dag = om2.MDagPath.getAPathTo(obj)
    xform_name = cmds.rename(dag.partialPathName(), name)

    # Assign per-face-vertex quad UVs cleanly
    if len(quad_uvs) == len(quads):
        uv_flat = quad_uvs.reshape(-1, 2)
        n_uv = len(uv_flat)
        u_arr = om2.MFloatArray(uv_flat[:, 0].astype(np.float32).tolist())
        v_arr = om2.MFloatArray(uv_flat[:, 1].astype(np.float32).tolist())
        uv_counts = om2.MIntArray([4] * len(quads))
        uv_ids = om2.MIntArray(list(range(n_uv)))
        fn_mesh.setUVs(u_arr, v_arr)
        fn_mesh.assignUVs(uv_counts, uv_ids)

    mesh_presets._set_string_attr(xform_name, mesh_presets.PRESET_ID_ATTR, GNM_PRESET_ID)
    try:
        cmds.sets(xform_name, edit=True, forceElement="initialShadingGroup")
    except Exception:
        pass
    try:
        cmds.polySoftEdge(xform_name, angle=65.0, constructionHistory=False)
    except Exception:
        pass
    return xform_name


# ---------------------------------------------------------------------------
# GLR-Small 729 Dense Landmark Regressor (`ai_edge_litert` Interpreter)
# ---------------------------------------------------------------------------

def _get_glr_interpreter():
    global _GLR_INTERP_CACHE, _GLR_IO_CACHE
    if _GLR_INTERP_CACHE is not None and _GLR_IO_CACHE is not None:
        return _GLR_INTERP_CACHE, _GLR_IO_CACHE
    if not is_glr_available():
        return None, None

    _ensure_vendor_path()
    try:
        from ai_edge_litert.interpreter import Interpreter
    except Exception:
        return None, None

    interp = Interpreter(model_path=GNM_GLR_TFLITE)
    interp.allocate_tensors()
    in_det = interp.get_input_details()
    out_det = interp.get_output_details()
    in_idx = int(in_det[0]["index"])
    pts_idx = out_idx_var = None
    for od in out_det:
        sh = tuple(int(x) for x in od["shape"])
        if len(sh) == 3 and sh[2] == 2:
            pts_idx = int(od["index"])
        elif len(sh) == 3 and sh[2] == 1:
            out_idx_var = int(od["index"])
    if pts_idx is None:
        pts_idx = int(out_det[0]["index"])
    if out_idx_var is None:
        out_idx_var = int(out_det[-1]["index"])

    _GLR_INTERP_CACHE = interp
    _GLR_IO_CACHE = (in_idx, pts_idx, out_idx_var)
    return _GLR_INTERP_CACHE, _GLR_IO_CACHE


def detect_glr729_landmarks(
    bgr_img: np.ndarray,
) -> Optional[Tuple[Tuple[int, int, int, int], np.ndarray, np.ndarray, np.ndarray, str]]:
    """Run Google GLR-Small (729 landmarks + per-point sigma) on `bgr_img`.

    Returns `(bbox_xywh, pts_img (729, 2), sigmas_img (729,), lm5_2d (5, 2), "GLR729")` or None.
    """
    from maya_geotracker import face_align

    interp, io_idxs = _get_glr_interpreter()
    if interp is None or io_idxs is None:
        return None

    det_yunet = face_align._detect_face_yunet(bgr_img)
    if det_yunet is None:
        return None
    bbox, lm5_2d, _score = det_yunet
    bx, by, bw, bh = bbox

    meta = _load_glr_metadata()
    roi_info = meta.get("roi_info", {})
    roi_w = int(roi_info.get("roi_size", {}).get("width", 448))
    roi_h = int(roi_info.get("roi_size", {}).get("height", 448))
    exp_fac = float(roi_info.get("expansion_factor", 0.2))

    # Build upright square crop matching GLR's ROI specification (constant zero padding)
    cx = float(bx) + 0.5 * float(bw)
    cy = float(by) + 0.5 * float(bh)
    side = max(float(bw), float(bh), 16.0) * (1.0 + 2.0 * exp_fac)
    roi_scale = float(roi_w) / side

    M = np.array([
        [roi_scale, 0.0, 0.5 * float(roi_w) - roi_scale * cx],
        [0.0, roi_scale, 0.5 * float(roi_h) - roi_scale * cy],
    ], dtype=np.float32)
    M_inv = cv2.invertAffineTransform(M)

    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    crop = cv2.warpAffine(
        rgb, M, (roi_w, roi_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    in_idx, pts_idx, var_idx = io_idxs
    interp.set_tensor(in_idx, crop[None, ...].astype(np.uint8))
    interp.invoke()

    pts_roi = np.asarray(interp.get_tensor(pts_idx)[0], dtype=np.float64)  # (729, 2)
    var_roi = np.asarray(interp.get_tensor(var_idx)[0, :, 0], dtype=np.float64)  # (729,)

    pts_h = np.hstack([pts_roi, np.ones((len(pts_roi), 1), dtype=np.float64)])
    pts_img = pts_h @ M_inv.T
    sigmas_img = np.sqrt(np.maximum(var_roi, 1e-6)) / max(1e-6, roi_scale)

    return bbox, pts_img, sigmas_img, lm5_2d, "GLR729"


def solve_pnp_from_glr(
    bgr_img: np.ndarray,
    K_img: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
    scale: np.ndarray,
    mesh_transform: Optional[str] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, float, Tuple[int, int, int, int], np.ndarray]]:
    """Solve 6-DoF head pose via GLR-Small 383 `hockey_mask` outer facial skin landmarks (subset-aware).

    Returns `(R_cv, t_cv, med_err_px, bbox_xywh, pts_img_729)` or None.
    """
    from maya_geotracker import face_align

    det = detect_glr729_landmarks(bgr_img)
    if det is None:
        return None
    dense_map = get_gnm_dense_landmark_mapping(mesh_transform=mesh_transform)
    if dense_map is None:
        return None

    bbox, pts_img, sigmas_img, lm5_2d, _be = det
    img_h, img_w = bgr_img.shape[:2]
    slots = dense_map["mp_indices"]
    vids = dense_map["tri_verts"][:, 0]
    nv, _id_b = load_gnm_identity_basis(mesh_transform=mesh_transform)

    sc = np.asarray(scale, dtype=np.float64).reshape(1, 3)
    obj_all = nv[vids] * sc
    obs_all = pts_img[slots]
    sig_all = sigmas_img[slots]

    in_frame = (
        (obs_all[:, 0] >= 2.0) & (obs_all[:, 0] <= float(img_w) - 2.0)
        & (obs_all[:, 1] >= 2.0) & (obs_all[:, 1] <= float(img_h) - 2.0)
    )
    if int(np.sum(in_frame)) < 16:
        return None

    sig_thresh = max(12.0, float(np.percentile(sig_all[in_frame], 85)))
    good = in_frame & (sig_all <= sig_thresh)
    if int(np.sum(good)) < 16:
        good = in_frame

    obj_pts = obj_all[good].astype(np.float64)
    img_pts = obs_all[good].astype(np.float64)

    # Seed from 5-pt YuNet PnP when available for rock-solid frontal/3/4 convergence
    pnp5 = face_align._solve_pnp_from_5_landmarks(
        get_gnm_5_landmarks_3d(mesh_transform=mesh_transform) * sc, lm5_2d, K_img, dist_coeffs
    )
    try:
        if pnp5 is not None:
            R0, t0, _e5 = pnp5
            rv0, _ = cv2.Rodrigues(R0)
            ok, rv, tv = cv2.solvePnP(
                obj_pts, img_pts, K_img, dist_coeffs,
                rvec=rv0.copy(), tvec=t0.reshape(3, 1).copy(),
                useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
            )
        else:
            ok, rv, tv = cv2.solvePnP(
                obj_pts, img_pts, K_img, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
            )
        if not ok:
            return None
        rv, tv = cv2.solvePnPRefineLM(obj_pts, img_pts, K_img, dist_coeffs, rv, tv)
        R_cv, _ = cv2.Rodrigues(rv)
        if float(tv[2, 0]) <= 1e-2:
            return None
        if float((R_cv @ np.array([0.0, 0.0, 1.0]))[2]) >= -0.05:
            return None
        proj, _ = cv2.projectPoints(obj_all[in_frame], rv, tv, K_img, dist_coeffs)
        errs = np.linalg.norm(proj.reshape(-1, 2) - obs_all[in_frame], axis=1)
        med_err = float(np.median(errs)) if len(errs) else 0.0
    except cv2.error:
        return None

    return R_cv, tv, med_err, bbox, pts_img
