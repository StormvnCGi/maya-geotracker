"""3D Surface Mesh Warp (Mocha-PowerMesh-Grade) for Maya GeoTracker v1.3.0.

Combines:
1. Interactive incremental Paint Brush / Soft-Selection vertex weight editing
   (+ Add, - Erase, Set Replace, Smooth Border, or 1-click Auto Face Skin).
2. Tight-ROI Bidirectional DIS Optical Flow + Ref-Frame LK/NCC Anchor.
3. 2-Stage Coarse-to-Fine Direct Photometric Inverse Compositional (11x11 -> 7x7
   perspective-warped) Patch Refinement with strong zero-slip lock weighting.
4. Optional balanced MediaPipe 478 exact barycentric landmark lock on ICT-FaceKit meshes.
5. Warp Keyframes + Bidirectional Sculpt-and-Refine (C1 Cubic Hermite blending).
6. Zero-lag resolution-scaled Sparse SPD Gauss-Newton (1-ring graph Laplacian + Jacobi-CG
   + viewing-ray depth damping) with targeted Anti-Fold crease guard.
7. Auto-Adaptive SVD Bake (<= 0.005 cm, up to 120 modes) OR Lossless Full-Rank Bake
   (0.0000 cm exact, crash-proof, self-contained in .ma/.mb) with live Envelope control
   and clean Alembic (.abc) export.
"""

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import cv2
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.signal import savgol_filter

import maya.cmds as cmds
import maya.mel as mel
import maya.api.OpenMaya as om2
import maya.api.OpenMayaUI as omui2

import maya_geotracker.state as state_mod
from maya_geotracker import camera_utils, face_tracker, tracker


WARP_BS_NAME = "geoTrack_surfaceWarpBS"
WARP_COLOR_SET = "geoTrackWarpWeights"
WARP_CACHE_NAME = "geoTrack_surfaceWarpCache"
WARP_CACHE_BLEND = "geoTrack_surfaceWarpCacheBlend"
WARP_HISTORY_SWITCH = "geoTrack_surfaceWarpSwitch"

# Dimensionless ratios relative to j2 = max(med_j, 4.0) ** 2:
# (lam_lap, lam_nrm, lam_temp, lam_rest, max_disp_px, relax_iters, bake_smooth_win)
STIFFNESS_PRESETS: Dict[str, Tuple[float, float, float, float, float, int, int]] = {
    "absolute_lock": (0.055, 0.045, 0.006, 0.0008, 64.0, 0, 0),
    "elastic_skin": (0.11, 0.09, 0.020, 0.002, 48.0, 0, 3),
    "soft_cloth": (0.065, 0.05, 0.012, 0.001, 64.0, 0, 3),
    "smooth_low_jitter": (0.32, 0.20, 0.065, 0.006, 36.0, 1, 5),
}


# ---------------------------------------------------------------------------
# Mesh Topology, Adjacency, Laplacian, Relax & Normals
# ---------------------------------------------------------------------------

def _get_mesh_verts_and_tris(mesh_transform: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(V_local (N,3), tri_idx (T,3), tri_face_ids (T,))` for `mesh_transform`."""
    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)
    pts_raw = fn_mesh.getPoints(om2.MSpace.kObject)
    V = np.asarray(pts_raw, dtype=np.float64)[:, :3].copy()
    tri_idx, tri_face_ids = tracker._get_cached_mesh_topology(fn_mesh, mesh_dag)
    return V, tri_idx, tri_face_ids


def _build_mesh_adjacency(num_verts: int, tri_idx: np.ndarray) -> sp.csr_matrix:
    """Return symmetric binary adjacency CSR matrix (0 on diagonal)."""
    if len(tri_idx) == 0 or num_verts <= 0:
        return sp.csr_matrix((num_verts, num_verts), dtype=np.float64)
    i0, i1, i2 = tri_idx[:, 0], tri_idx[:, 1], tri_idx[:, 2]
    rows = np.concatenate([i0, i1, i1, i2, i2, i0])
    cols = np.concatenate([i1, i0, i2, i1, i0, i2])
    vals = np.ones(len(rows), dtype=np.float64)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(num_verts, num_verts))
    A.sum_duplicates()
    A.data[:] = 1.0
    A.setdiag(0.0)
    A.eliminate_zeros()
    return A


def _build_mesh_laplacian(num_verts: int, tri_idx: np.ndarray) -> sp.csr_matrix:
    """Return symmetric 1-ring graph Laplacian CSR matrix `G = D - A` (membrane elasticity)."""
    A = _build_mesh_adjacency(num_verts, tri_idx)
    deg = np.asarray(A.sum(axis=1)).ravel()
    G = sp.diags(deg, format="csr") - A
    return G.tocsr()


def _build_row_norm_adjacency(num_verts: int, tri_idx: np.ndarray) -> sp.csr_matrix:
    """Return row-normalized 1-ring adjacency CSR matrix `A_norm` (isolated rows stay 0)."""
    A = _build_mesh_adjacency(num_verts, tri_idx)
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0.0, 1.0 / np.maximum(deg, 1.0), 0.0)
    return (sp.diags(inv_deg, format="csr") @ A).tocsr()


def _compute_vertex_normals(V: np.ndarray, tri_idx: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth unit vertex normals of shape `(N, 3)`."""
    n_verts = len(V)
    vn = np.zeros((n_verts, 3), dtype=np.float64)
    if len(tri_idx) == 0 or n_verts == 0:
        return vn
    v0 = V[tri_idx[:, 0]]
    v1 = V[tri_idx[:, 1]]
    v2 = V[tri_idx[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(vn, tri_idx[:, 0], fn)
    np.add.at(vn, tri_idx[:, 1], fn)
    np.add.at(vn, tri_idx[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return np.divide(vn, np.where(norms > 1e-8, norms, 1.0))


def _compute_vertex_rest_edge_lengths(V: np.ndarray, tri_idx: np.ndarray) -> np.ndarray:
    """Compute mean 1-ring incident edge length per vertex (`shape (N,)`, `float64`)."""
    n_verts = len(V)
    if n_verts == 0:
        return np.empty(0, dtype=np.float64)
    if len(tri_idx) == 0:
        return np.ones(n_verts, dtype=np.float64)
    i0, i1, i2 = tri_idx[:, 0], tri_idx[:, 1], tri_idx[:, 2]
    e01 = np.linalg.norm(V[i1] - V[i0], axis=1)
    e12 = np.linalg.norm(V[i2] - V[i1], axis=1)
    e20 = np.linalg.norm(V[i0] - V[i2], axis=1)

    el_sum = np.zeros(n_verts, dtype=np.float64)
    el_cnt = np.zeros(n_verts, dtype=np.float64)
    for a, b, el in ((i0, i1, e01), (i1, i2, e12), (i2, i0, e20)):
        np.add.at(el_sum, a, el)
        np.add.at(el_sum, b, el)
        np.add.at(el_cnt, a, 1.0)
        np.add.at(el_cnt, b, 1.0)

    nz = el_cnt > 0.0
    fallback = float(np.median(el_sum[nz] / el_cnt[nz])) if np.any(nz) else 1.0
    return np.where(nz, el_sum / np.maximum(el_cnt, 1.0), max(fallback, 1e-4))


def _spatial_relax_displacements(
    V_base_full: np.ndarray,
    D_full: np.ndarray,
    A_norm: sp.csr_matrix,
    A_adj: sp.csr_matrix,
    tri_idx: np.ndarray,
    area_ref: np.ndarray,
    n_ref_u: np.ndarray,
    pin_mask: np.ndarray,
    relax_iters: int = 1,
    alpha: float = 0.28,
    edge_len_ref: Optional[np.ndarray] = None,
    max_spike_ratio: float = 0.55,
) -> np.ndarray:
    """Apply masked Laplacian relax, Anti-Fold crease guard, and surgical spike guard."""
    D = D_full.astype(np.float64).copy()
    has_pin = pin_mask is not None and bool(np.any(pin_mask))
    for _ in range(max(0, int(relax_iters))):
        D = (1.0 - float(alpha)) * D + float(alpha) * (A_norm @ D)
        if has_pin:
            D[pin_mask] = 0.0

    if len(tri_idx) > 0:
        real_tri = area_ref >= 0.002
        for _ in range(6):
            V_def = V_base_full + D
            n_cur = np.cross(
                V_def[tri_idx[:, 1]] - V_def[tri_idx[:, 0]],
                V_def[tri_idx[:, 2]] - V_def[tri_idx[:, 0]],
            )
            n_cur_u = n_cur / np.maximum(np.linalg.norm(n_cur, axis=1, keepdims=True), 1e-12)
            bad_tri = real_tri & (np.sum(n_ref_u * n_cur_u, axis=1) < 0.20)
            if not np.any(bad_tri):
                break
            bad_verts = np.zeros(len(V_base_full), dtype=bool)
            bt = tri_idx[bad_tri]
            bad_verts[bt[:, 0]] = True
            bad_verts[bt[:, 1]] = True
            bad_verts[bt[:, 2]] = True
            fix_mask = bad_verts | ((A_adj @ bad_verts.astype(np.float64)) > 0.0)
            if has_pin:
                fix_mask &= ~pin_mask
            if not np.any(fix_mask):
                break
            D_avg = A_norm @ D
            D[fix_mask] = 0.40 * D[fix_mask] + 0.60 * D_avg[fix_mask]
            if has_pin:
                D[pin_mask] = 0.0

    if edge_len_ref is not None and len(edge_len_ref) == len(D):
        limit = float(max_spike_ratio) * np.maximum(edge_len_ref, 1e-4)
        for _ in range(4):
            D_avg = A_norm @ D
            spike_mag = np.linalg.norm(D - D_avg, axis=1)
            spike_mask = spike_mag > limit
            if has_pin:
                spike_mask &= ~pin_mask
            if not np.any(spike_mask):
                break
            D[spike_mask] = 0.25 * D[spike_mask] + 0.75 * D_avg[spike_mask]
            if has_pin:
                D[pin_mask] = 0.0

    return D


def _weights_dict_to_array(weights_dict: Dict[int, float], num_verts: int) -> np.ndarray:
    """Convert sparse `{vid: w}` dict to dense `float64` array clamped `[0, 1]`."""
    arr = np.zeros(num_verts, dtype=np.float64)
    for k, v in weights_dict.items():
        idx = int(k)
        if 0 <= idx < num_verts:
            arr[idx] = float(np.clip(v, 0.0, 1.0))
    return arr


def _array_to_weights_dict(arr: np.ndarray, eps: float = 1e-4) -> Dict[int, float]:
    """Convert dense `[0, 1]` vertex weights to compact rounded dict."""
    nz = np.where(arr > eps)[0]
    return {int(i): round(float(np.clip(arr[i], 0.0, 1.0)), 4) for i in nz}


def _feather_binary_selection(
    A: sp.csr_matrix, selected_mask: np.ndarray, feather_rings: int = 3
) -> np.ndarray:
    """Feather a hard binary vertex mask outward across `feather_rings` rings."""
    w = selected_mask.astype(np.float64).copy()
    if feather_rings <= 0:
        return w
    default_factors = [0.65, 0.35, 0.12]
    if feather_rings <= len(default_factors):
        factors = default_factors[:feather_rings]
    else:
        factors = [max(0.05, 1.0 - float(r + 1) / float(feather_rings + 1)) for r in range(feather_rings)]

    visited = selected_mask.copy()
    frontier = selected_mask.copy()
    for fac in factors:
        nbrs = (A @ frontier.astype(np.float64)) > 0.0
        ring = nbrs & (~visited)
        if not np.any(ring):
            break
        w[ring] = fac
        visited |= ring
        frontier = ring
    return w


def _laplacian_smooth_weights(
    A: sp.csr_matrix, w: np.ndarray, iters: int = 4, anchor_zero: Optional[np.ndarray] = None
) -> np.ndarray:
    """Smooth vertex weights in `[0, 1]` across mesh topology, optionally keeping anchors at 0."""
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0.0, 1.0 / np.maximum(deg, 1.0), 0.0)
    out = w.astype(np.float64).copy()
    for _ in range(max(0, int(iters))):
        avg = (A @ out) * inv_deg
        out = np.where(deg > 0.0, 0.5 * out + 0.5 * avg, out)
        if anchor_zero is not None:
            out[anchor_zero] = 0.0
    return np.clip(out, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Warp BlendShape / Cache Lookup & Envelope Controls
# ---------------------------------------------------------------------------

def find_warp_blendshape(mesh_transform: str) -> Optional[str]:
    """Return existing `geoTrack_surfaceWarpBS*` blendShape node on `mesh_transform`, or None."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return None
    hist = cmds.listHistory(mesh_transform, pruneDagObjects=True) or []
    for n in hist:
        if cmds.nodeType(n) == "blendShape" and n.startswith(WARP_BS_NAME):
            return n
    return None


def find_warp_cache_nodes(mesh_transform: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Return `(cacheFile, cacheBlend, historySwitch)` nodes attached for surface warp, or Nones."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return None, None, None
    hist = cmds.listHistory(mesh_transform, pruneDagObjects=True) or []
    c_node = c_blend = h_switch = None
    for n in hist:
        nt = cmds.nodeType(n)
        if nt == "cacheFile" and n.startswith(WARP_CACHE_NAME) and c_node is None:
            c_node = n
        elif nt == "cacheBlend" and n.startswith(WARP_CACHE_BLEND) and c_blend is None:
            c_blend = n
        elif nt == "historySwitch" and n.startswith(WARP_HISTORY_SWITCH) and h_switch is None:
            h_switch = n
    return c_node, c_blend, h_switch


def get_warp_node_label(mesh_transform: str) -> str:
    """Return human-readable active warp deformer/cache status."""
    bs = find_warp_blendshape(mesh_transform)
    if bs:
        return bs
    c_node, _cb, _hs = find_warp_cache_nodes(mesh_transform)
    if c_node:
        return f"{c_node} (.mcx)"
    return ""


def set_warp_envelope(mesh_transform: str, val: float) -> Tuple[bool, str]:
    """Live-adjust active Surface Mesh Warp strength (`blendShape.envelope` or `cacheBlend`)."""
    v = float(np.clip(val, 0.0, 1.0))
    bs = find_warp_blendshape(mesh_transform)
    if bs and cmds.objExists(f"{bs}.envelope"):
        plug = f"{bs}.envelope"
        if not cmds.getAttr(plug, lock=True):
            cmds.setAttr(plug, v)
        return True, f"Warp Strength ({bs}.envelope) = {int(round(v * 100.0))}%"

    _c_node, _c_blend, h_switch = find_warp_cache_nodes(mesh_transform)
    if h_switch and cmds.objExists(f"{h_switch}.envelope"):
        plug = f"{h_switch}.envelope"
        if not cmds.getAttr(plug, lock=True):
            cmds.setAttr(plug, v)
        if cmds.objExists(f"{h_switch}.playFromCache"):
            try:
                cmds.setAttr(f"{h_switch}.playFromCache", 1 if v > 1e-4 else 0)
            except Exception:
                pass
        return True, f"Warp Cache ({h_switch}.envelope) = {int(round(v * 100.0))}%"
    if h_switch and cmds.objExists(f"{h_switch}.playFromCache"):
        try:
            cmds.setAttr(f"{h_switch}.playFromCache", 1 if v > 1e-4 else 0)
        except Exception:
            pass
        return True, f"Warp Cache ({h_switch}) = {'ON' if v > 1e-4 else 'OFF'}"

    return False, "No Surface Mesh Warp deformer/cache found on Target Mesh."


def get_warp_envelope(mesh_transform: str) -> float:
    """Return current warp strength in `[0.0, 1.0]`."""
    bs = find_warp_blendshape(mesh_transform)
    if bs and cmds.objExists(f"{bs}.envelope"):
        try:
            return float(cmds.getAttr(f"{bs}.envelope"))
        except Exception:
            return 1.0
    _c_node, _c_blend, h_switch = find_warp_cache_nodes(mesh_transform)
    if h_switch and cmds.objExists(f"{h_switch}.envelope"):
        try:
            return float(cmds.getAttr(f"{h_switch}.envelope"))
        except Exception:
            return 1.0
    if h_switch and cmds.objExists(f"{h_switch}.playFromCache"):
        try:
            return 1.0 if cmds.getAttr(f"{h_switch}.playFromCache") else 0.0
        except Exception:
            return 1.0
    return 1.0


def _delete_warp_cache_nodes(mesh_transform: str) -> List[str]:
    """Safely remove `historySwitch` + `cacheBlend` + `cacheFile` preserving upstream mesh."""
    removed: List[str] = []
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return removed
    hist = cmds.listHistory(mesh_transform, pruneDagObjects=True) or []
    h_switches = [n for n in hist if cmds.nodeType(n) == "historySwitch" and n.startswith(WARP_HISTORY_SWITCH)]
    c_blends = [n for n in hist if cmds.nodeType(n) == "cacheBlend" and n.startswith(WARP_CACHE_BLEND)]
    c_files = [n for n in hist if cmds.nodeType(n) == "cacheFile" and n.startswith(WARP_CACHE_NAME)]

    # Reconnect upstream geometry directly to output shape before deleting historySwitch
    for hs in h_switches:
        try:
            src_geo = (
                cmds.listConnections(f"{hs}.input[0].inputGeometry", source=True, destination=False, plugs=True)
                or cmds.listConnections(f"{hs}.undeformedGeometry[0]", source=True, destination=False, plugs=True)
                or []
            )
            dst_geo = cmds.listConnections(f"{hs}.outputGeometry[0]", source=False, destination=True, plugs=True) or []
            if src_geo and dst_geo:
                for dst_p in dst_geo:
                    cmds.connectAttr(src_geo[0], dst_p, force=True)
        except Exception:
            pass
        try:
            cmds.delete(hs)
            removed.append(hs)
        except Exception:
            pass

    for node in c_blends + c_files:
        if cmds.objExists(node):
            try:
                cmds.delete(node)
                removed.append(node)
            except Exception:
                pass
    return removed


def remove_surface_warp(mesh_transform: str) -> Tuple[bool, str]:
    """Delete `geoTrack_surfaceWarpBS` and/or `geoTrack_surfaceWarpCache*` from `mesh_transform`."""
    state = state_mod.GeoTrackerState.instance()
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False, "Select a valid Target Mesh first."
    hist = cmds.listHistory(mesh_transform, pruneDagObjects=True) or []
    found_bs = [n for n in hist if cmds.nodeType(n) == "blendShape" and n.startswith(WARP_BS_NAME)]
    if state.mesh_warp_node and cmds.objExists(state.mesh_warp_node) and state.mesh_warp_node not in found_bs:
        if state.mesh_warp_node.startswith(WARP_BS_NAME):
            found_bs.append(state.mesh_warp_node)

    removed: List[str] = []
    for n in found_bs:
        try:
            cmds.delete(n)
            removed.append(n)
        except Exception:
            pass
    removed.extend(_delete_warp_cache_nodes(mesh_transform))

    state.mesh_warp_node = ""
    state.save_to_scene()
    state.notify()
    if not removed:
        return True, "No Surface Mesh Warp deformer/cache to remove."
    return True, f"Removed Surface Mesh Warp node(s): {', '.join(removed)}."


def _temporarily_disable_warp(mesh_transform: str) -> List[Tuple[str, float]]:
    """Disable any active warp deformer/cache temporarily; returns restore list `(plug, val)`."""
    saved: List[Tuple[str, float]] = []
    bs = find_warp_blendshape(mesh_transform)
    if bs and cmds.objExists(f"{bs}.envelope"):
        plug = f"{bs}.envelope"
        try:
            val = float(cmds.getAttr(plug))
            if not cmds.getAttr(plug, lock=True):
                saved.append((plug, val))
                cmds.setAttr(plug, 0.0)
        except Exception:
            pass
    _c_node, _c_blend, h_switch = find_warp_cache_nodes(mesh_transform)
    if h_switch and cmds.objExists(f"{h_switch}.envelope"):
        plug = f"{h_switch}.envelope"
        try:
            val = float(cmds.getAttr(plug))
            if not cmds.getAttr(plug, lock=True):
                saved.append((plug, val))
                cmds.setAttr(plug, 0.0)
        except Exception:
            pass
    if h_switch and cmds.objExists(f"{h_switch}.playFromCache"):
        plug = f"{h_switch}.playFromCache"
        try:
            val = float(cmds.getAttr(plug))
            if not cmds.getAttr(plug, lock=True):
                saved.append((plug, val))
                cmds.setAttr(plug, 0.0)
        except Exception:
            pass
    return saved


def _restore_warp_plugs(saved: List[Tuple[str, float]]) -> None:
    for plug, val in saved:
        if cmds.objExists(plug):
            try:
                if not cmds.getAttr(plug, lock=True):
                    cmds.setAttr(plug, val)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Brush / Soft-Selection Weight Capture & Preview
# ---------------------------------------------------------------------------

def select_warp_region(mesh_transform: str, threshold: float = 0.5) -> Tuple[bool, str, int]:
    """Select saved active warp vertices on `mesh_transform` so users can edit with Paint Brush."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False, "Select a valid Target Mesh first.", 0
    state = state_mod.GeoTrackerState.instance()
    w_dict = getattr(state, "mesh_warp_weights", {}) or {}
    if not w_dict:
        return False, "No saved warp region to select.", 0

    try:
        mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
        fn_mesh = om2.MFnMesh(mesh_dag)
        n_verts = int(fn_mesh.numVertices)
        vids = [int(k) for k, v in w_dict.items() if 0 <= int(k) < n_verts and float(v) >= float(threshold)]
        if not vids:
            vids = [int(k) for k, v in w_dict.items() if 0 <= int(k) < n_verts and float(v) > 0.1]
        if not vids:
            return False, "No active warp vertices above threshold.", 0

        fn_comp = om2.MFnSingleIndexedComponent()
        comp = fn_comp.create(om2.MFn.kMeshVertComponent)
        fn_comp.addElements(vids)
        sel_list = om2.MSelectionList()
        sel_list.add((mesh_dag, comp))

        cmds.hilite(mesh_transform, replace=True)
        cmds.selectMode(component=True)
        cmds.selectType(vertex=True)
        om2.MGlobal.setActiveSelectionList(sel_list, om2.MGlobal.kReplaceList)
        return True, f"Selected {len(vids)} active warp vertices.", len(vids)
    except Exception as exc:
        return False, f"Failed to select warp region: {exc}", 0


def launch_paint_brush(mesh_transform: str, load_existing: bool = True) -> Tuple[bool, str]:
    """Enter Vertex Mode with Soft-Selection + Paint Select Brush on `mesh_transform`."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False, "Select a valid Target Mesh first."
    try:
        state = state_mod.GeoTrackerState.instance()
        loaded_cnt = 0
        if load_existing and getattr(state, "mesh_warp_weights", None):
            ok_sel, _msg_sel, loaded_cnt = select_warp_region(mesh_transform, threshold=0.5)
            if not ok_sel:
                cmds.select(mesh_transform, replace=True)
                cmds.hilite(mesh_transform, replace=True)
                cmds.selectMode(component=True)
                cmds.selectType(vertex=True)
        else:
            cmds.select(mesh_transform, replace=True)
            cmds.hilite(mesh_transform, replace=True)
            cmds.selectMode(component=True)
            cmds.selectType(vertex=True)
        try:
            cmds.softSelect(edit=True, softSelectEnabled=True)
        except Exception:
            pass
        try:
            mel.eval("ArtPaintSelectTool;")
        except Exception:
            try:
                ctx = "geoTrackerArtSelectCtx"
                if not cmds.artSelectCtx(ctx, exists=True):
                    cmds.artSelectCtx(ctx)
                cmds.setToolTo(ctx)
            except Exception:
                cmds.setToolTo("selectSuperContext")
        if loaded_cnt > 0:
            return True, (
                f"Paint / Edit Brush active on '{mesh_transform}' ({loaded_cnt} existing verts loaded). "
                "Shift+Drag to add, Ctrl+Drag to erase, B+Drag to resize brush, then click "
                "'+ Add Region', '- Erase Region', or 'Set (Replace)'."
            )
        return True, (
            f"Paint / Edit Brush active on '{mesh_transform}'. Paint vertices (hold B+Drag to resize brush, "
            "Shift+Drag to add, Ctrl+Drag to erase), then click '+ Add Region', '- Erase Region', or 'Set (Replace)'."
        )
    except Exception as exc:
        return False, f"Failed to launch Paint Brush: {exc}"


def _read_rich_selection_vertex_weights(mesh_transform: str) -> Tuple[np.ndarray, bool]:
    """Read soft-selection weights for `mesh_transform` vertices via OM2 `getRichSelection`."""
    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)
    n_verts = int(fn_mesh.numVertices)
    weights = np.zeros(n_verts, dtype=np.float64)
    has_partial = False
    target_path = mesh_dag.fullPathName()

    rsel = om2.MGlobal.getRichSelection()
    sel_list = rsel.getSelection()
    it = om2.MItSelectionList(sel_list)
    while not it.isDone():
        try:
            dag, comp = it.getComponent()
            if dag.node().apiType() == om2.MFn.kTransform:
                dag.extendToShape()
        except Exception:
            it.next()
            continue

        if dag.fullPathName() != target_path or comp.isNull():
            it.next()
            continue

        api_t = comp.apiType()
        if api_t == om2.MFn.kMeshVertComponent:
            fn_comp = om2.MFnSingleIndexedComponent(comp)
            elems = fn_comp.getElements()
            if fn_comp.hasWeights:
                for k, vid in enumerate(elems):
                    w = float(np.clip(fn_comp.weight(k).influence, 0.0, 1.0))
                    if 0 <= vid < n_verts:
                        weights[vid] = max(weights[vid], w)
                        if 0.01 < w < 0.99:
                            has_partial = True
            else:
                for vid in elems:
                    if 0 <= vid < n_verts:
                        weights[vid] = 1.0
        elif api_t == om2.MFn.kMeshEdgeComponent:
            fn_comp = om2.MFnSingleIndexedComponent(comp)
            elems = fn_comp.getElements()
            for k, eid in enumerate(elems):
                w = float(np.clip(fn_comp.weight(k).influence, 0.0, 1.0)) if fn_comp.hasWeights else 1.0
                if 0.01 < w < 0.99:
                    has_partial = True
                v0, v1 = fn_mesh.getEdgeVertices(int(eid))
                for vid in (v0, v1):
                    if 0 <= vid < n_verts:
                        weights[vid] = max(weights[vid], w)
        elif api_t == om2.MFn.kMeshPolygonComponent:
            fn_comp = om2.MFnSingleIndexedComponent(comp)
            elems = fn_comp.getElements()
            for k, fid in enumerate(elems):
                w = float(np.clip(fn_comp.weight(k).influence, 0.0, 1.0)) if fn_comp.hasWeights else 1.0
                if 0.01 < w < 0.99:
                    has_partial = True
                for vid in fn_mesh.getPolygonVertices(int(fid)):
                    if 0 <= vid < n_verts:
                        weights[vid] = max(weights[vid], w)

        it.next()

    return weights, has_partial


def capture_soft_selection_weights(
    mesh_transform: str, feather_rings: int = 3, mode: str = "replace"
) -> Tuple[bool, str, int]:
    """Capture/merge/erase current vertex/edge/face (soft) selection in `state.mesh_warp_weights`."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False, "Select a valid Target Mesh first.", 0

    mode_norm = str(mode or "replace").lower()
    if mode_norm not in ("replace", "add", "subtract"):
        mode_norm = "replace"

    try:
        sel_w, has_partial = _read_rich_selection_vertex_weights(mesh_transform)
    except Exception as exc:
        return False, f"Failed to read selection: {exc}", 0

    if not np.any(sel_w > 1e-4):
        return False, "No vertices/edges/faces selected on Target Mesh. Paint or select a region first.", 0

    state = state_mod.GeoTrackerState.instance()
    n_verts = len(sel_w)

    if mode_norm == "subtract":
        if not state.mesh_warp_weights:
            return False, "Define a Warp Region first before erasing vertices.", 0
        cur_w = _weights_dict_to_array(state.mesh_warp_weights, n_verts)
        if has_partial:
            final_w = cur_w * (1.0 - np.clip(sel_w, 0.0, 1.0))
            final_w[final_w < 0.01] = 0.0
            n_erased = int(np.sum(sel_w > 0.05))
            tail = f"Erased (soft) {n_erased} verts"
        else:
            _V, tri_idx, _fids = _get_mesh_verts_and_tris(mesh_transform)
            A = _build_mesh_adjacency(n_verts, tri_idx)
            pin_mask = sel_w > 0.5
            ring1 = ((A @ pin_mask.astype(np.float64)) > 0.0) & (~pin_mask)
            final_w = cur_w.copy()
            final_w[ring1] *= 0.35
            final_w[pin_mask] = 0.0
            tail = f"Erased/pinned {int(np.sum(pin_mask))} rigid verts (0.0)"
    else:
        if not has_partial and feather_rings > 0:
            _V, tri_idx, _fids = _get_mesh_verts_and_tris(mesh_transform)
            A = _build_mesh_adjacency(n_verts, tri_idx)
            sel_w = _feather_binary_selection(A, sel_w >= 0.999, feather_rings=feather_rings)
        if mode_norm == "add" and state.mesh_warp_weights:
            cur_w = _weights_dict_to_array(state.mesh_warp_weights, n_verts)
            final_w = np.maximum(cur_w, sel_w)
            n_added = int(np.sum(final_w > cur_w + 1e-4))
            tail = f"Added to Warp Region (+{n_added} verts updated"
        else:
            final_w = sel_w
            tail = (
                "Captured Warp Region ("
                + ("soft-selection" if has_partial else f"auto-feathered {feather_rings} rings")
            )

    w_dict = _array_to_weights_dict(final_w)
    state.mesh_warp_weights = w_dict
    state.save_to_scene()
    n_act = len(w_dict)
    n_core = int(np.sum(final_w >= 0.99))
    if mode_norm == "subtract":
        msg = f"{tail}; {n_act} active warp verts remain ({n_core} core 1.0)."
    else:
        msg = f"{tail}): {n_act} active verts ({n_core} core 1.0)."
    state.last_status = msg
    state.notify()
    return True, msg, n_act


def pin_selected_rigid(mesh_transform: str) -> Tuple[bool, str, int]:
    """Zero out currently selected vertices (with a 1-ring smooth transition) so they stay rigid."""
    return capture_soft_selection_weights(mesh_transform, feather_rings=0, mode="subtract")


def smooth_warp_weights(mesh_transform: str, iterations: int = 2) -> Tuple[bool, str, int]:
    """Smooth the saved warp weight map boundary via topology Laplacian feathering."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False, "Select a valid Target Mesh first.", 0
    state = state_mod.GeoTrackerState.instance()
    if not state.mesh_warp_weights:
        return False, "No Warp Region defined yet to smooth.", 0

    _V, tri_idx, _fids = _get_mesh_verts_and_tris(mesh_transform)
    n_verts = len(_V)
    cur_w = _weights_dict_to_array(state.mesh_warp_weights, n_verts)
    A = _build_mesh_adjacency(n_verts, tri_idx)
    w = _laplacian_smooth_weights(A, cur_w, iters=max(1, int(iterations)))
    w[w < 0.02] = 0.0

    w_dict = _array_to_weights_dict(w)
    state.mesh_warp_weights = w_dict
    state.save_to_scene()
    msg = f"Smoothed Warp Region border ({max(1, int(iterations))} passes): {len(w_dict)} active verts."
    state.last_status = msg
    state.notify()
    return True, msg, len(w_dict)


def build_auto_face_skin_weights(mesh_transform: str) -> Tuple[bool, str, int]:
    """Auto-build smooth warp weights for ICT-FaceKit face skin (keeps brows & lower forehead deformable)."""
    from maya_geotracker import face_reshape

    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False, "Select a valid Target Mesh first.", 0
    if not face_reshape.is_reshapable_mesh(mesh_transform):
        return False, "Auto Face Skin requires 'Head (VFX Clean)' or 'Face Mask (VFX Front)'.", 0

    V, tri_idx, _tri_face_ids = _get_mesh_verts_and_tris(mesh_transform)
    n_verts = len(V)
    V_neu, _ = face_reshape.load_identity_basis(mesh_transform)
    slots, v_ids = face_reshape.get_mesh_68_landmark_indices(mesh_transform)
    slot_map = {int(s): V_neu[int(v)] for s, v in zip(slots, v_ids)}

    brows = np.asarray([slot_map[i] for i in range(17, 27) if i in slot_map], dtype=np.float64)
    r_eye = np.asarray([slot_map[i] for i in range(36, 42) if i in slot_map], dtype=np.float64)
    l_eye = np.asarray([slot_map[i] for i in range(42, 48) if i in slot_map], dtype=np.float64)

    pin_mask = np.zeros(n_verts, dtype=bool)
    if face_reshape.get_head_model_type(mesh_transform) == "gnm":
        # On Google GNM Head, use the canonical outer-face `hockey_mask` vertex group
        # and pin 100% of hair, ears, neck, eyeballs, teeth, gums, and tongue at 0.0.
        from maya_geotracker import gnm_model
        hm = gnm_model.get_gnm_vertex_group("hockey_mask", mesh_transform=mesh_transform)
        int_m = gnm_model.get_gnm_internal_mask(mesh_transform=mesh_transform)
        if hm is not None and len(hm) == n_verts:
            pin_mask = (~hm) | int_m
        else:
            pin_mask |= int_m
    else:
        if len(brows) > 0:
            y_brow_max = float(np.max(brows[:, 1]))
            if len(r_eye) > 0 and len(l_eye) > 0:
                y_eye_top = float(max(np.max(r_eye[:, 1]), np.max(l_eye[:, 1])))
            else:
                y_eye_top = y_brow_max - 0.8
            y_cut_top = y_brow_max + 0.55 * max(0.6, y_brow_max - y_eye_top)
            pin_mask |= V_neu[:, 1] > y_cut_top

        iod = (
            float(np.linalg.norm(l_eye.mean(axis=0) - r_eye.mean(axis=0)))
            if (len(r_eye) > 0 and len(l_eye) > 0)
            else 4.24
        )
        if float(V_neu[:, 2].min()) < -0.45 * iod:
            if len(r_eye) > 0 and len(l_eye) > 0:
                eye_z_min = float(min(np.min(r_eye[:, 2]), np.min(l_eye[:, 2])))
                pin_mask |= V_neu[:, 2] < (eye_z_min - 0.62 * iod)
            elif len(brows) > 0:
                pin_mask |= V_neu[:, 2] < (float(np.min(brows[:, 2])) - 0.66 * iod)
            chin = slot_map.get(8)
            if chin is not None:
                pin_mask |= V_neu[:, 1] < (float(chin[1]) - 0.15 * iod)

    w = np.where(pin_mask, 0.0, 1.0).astype(np.float64)
    A = _build_mesh_adjacency(n_verts, tri_idx)
    w = _laplacian_smooth_weights(A, w, iters=4, anchor_zero=pin_mask)
    w[~pin_mask] = np.clip(w[~pin_mask] * 1.15, 0.0, 1.0)
    w[w < 0.03] = 0.0

    state = state_mod.GeoTrackerState.instance()
    state.mesh_warp_weights = _array_to_weights_dict(w)
    state.save_to_scene()
    n_act = len(state.mesh_warp_weights)
    msg = f"Auto Face Skin warp weights ready: {n_act}/{n_verts} active verts (brows/forehead included, hair/neck pinned at 0)."
    state.last_status = msg
    state.notify()
    return True, msg, n_act


def set_all_unmasked_weights(mesh_transform: str) -> Tuple[bool, str, int]:
    """Set all non-excluded-face vertices to 1.0 with a 2-ring smooth boundary feather."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False, "Select a valid Target Mesh first.", 0

    state = state_mod.GeoTrackerState.instance()
    V, tri_idx, tri_face_ids = _get_mesh_verts_and_tris(mesh_transform)
    n_verts = len(V)
    excl_set = set(int(f) for f in (state.excluded_faces or []))
    if not excl_set:
        w = np.ones(n_verts, dtype=np.float64)
    else:
        in_excl = np.zeros(n_verts, dtype=bool)
        in_keep = np.zeros(n_verts, dtype=bool)
        for t_row, fid in zip(tri_idx, tri_face_ids):
            if int(fid) in excl_set:
                in_excl[t_row[0]] = True
                in_excl[t_row[1]] = True
                in_excl[t_row[2]] = True
            else:
                in_keep[t_row[0]] = True
                in_keep[t_row[1]] = True
                in_keep[t_row[2]] = True
        pure_excl = in_excl & (~in_keep)
        w = np.where(in_excl, 0.0, 1.0).astype(np.float64)
        A = _build_mesh_adjacency(n_verts, tri_idx)
        w = _laplacian_smooth_weights(A, w, iters=2, anchor_zero=pure_excl)
        w[w < 0.02] = 0.0

    state.mesh_warp_weights = _array_to_weights_dict(w)
    state.save_to_scene()
    msg = f"Set All Unmasked Warp Region: {len(state.mesh_warp_weights)}/{n_verts} active verts."
    state.last_status = msg
    state.notify()
    return True, msg, len(state.mesh_warp_weights)


def toggle_weight_preview(mesh_transform: str, enable: bool) -> Tuple[bool, str]:
    """Show/hide vertex weight heatmap (blue 0.0 -> yellow 0.5 -> red 1.0) on `mesh_transform`."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False, "Select a valid Target Mesh first."

    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)
    shape_name = mesh_dag.partialPathName()

    if not enable:
        try:
            existing_sets = fn_mesh.getColorSetNames() or []
            if WARP_COLOR_SET in existing_sets:
                cmds.polyColorSet(shape_name, delete=True, colorSet=WARP_COLOR_SET)
        except Exception:
            pass
        try:
            cmds.setAttr(f"{shape_name}.displayColors", 0)
        except Exception:
            pass
        try:
            omui2.M3dView.active3dView().refresh(False, True)
        except Exception:
            pass
        return True, "Warp weight heatmap hidden."

    state = state_mod.GeoTrackerState.instance()
    n_verts = int(fn_mesh.numVertices)
    w = _weights_dict_to_array(state.mesh_warp_weights, n_verts)

    r = np.clip((w - 0.35) / 0.35, 0.0, 1.0)
    g = np.where(w <= 0.5, np.clip(w / 0.5, 0.0, 1.0), np.clip((1.0 - w) / 0.5, 0.0, 1.0))
    b = np.clip((0.5 - w) / 0.5, 0.0, 1.0)

    try:
        existing_sets = fn_mesh.getColorSetNames() or []
        if WARP_COLOR_SET not in existing_sets:
            fn_mesh.createColorSet(WARP_COLOR_SET, False)
        fn_mesh.setCurrentColorSetName(WARP_COLOR_SET)
        colors = om2.MColorArray([
            om2.MColor((float(r[i]), float(g[i]), float(b[i]), 1.0)) for i in range(n_verts)
        ])
        v_ids = om2.MIntArray(list(range(n_verts)))
        fn_mesh.setVertexColors(colors, v_ids)
        cmds.setAttr(f"{shape_name}.displayColors", 1)
        cmds.setAttr(f"{shape_name}.displayColorChannel", "Diffuse", type="string")
    except Exception as exc:
        return False, f"Failed to display warp weight heatmap: {exc}"

    try:
        omui2.M3dView.active3dView().refresh(False, True)
    except Exception:
        pass
    return True, "Showing Warp Weight heatmap (Blue=0 rigid, Yellow=0.5 soft, Red=1.0 full warp)."


# ---------------------------------------------------------------------------
# Projection, NCC Patch Check & Direct Photometric Inverse Compositional Alignment
# ---------------------------------------------------------------------------

def _project_points_cv(
    pts_local_unscaled: np.ndarray,
    scale: np.ndarray,
    R_cv: np.ndarray,
    t_cv: np.ndarray,
    K_img: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Project local unscaled vertices `(M,3)` -> `(uv (M,2), pts_cv (M,3))`."""
    sc = np.asarray(scale, dtype=np.float64).reshape(1, 3)
    P_scaled = pts_local_unscaled * sc
    P_cv = (P_scaled @ R_cv.T) + t_cv.reshape(1, 3)
    z = np.maximum(P_cv[:, 2], 1e-4)
    xn = P_cv[:, 0] / z
    yn = P_cv[:, 1] / z
    if dist_coeffs is not None and (abs(float(dist_coeffs[0])) > 1e-12 or abs(float(dist_coeffs[1])) > 1e-12):
        k1, k2 = float(dist_coeffs[0]), float(dist_coeffs[1])
        r2 = xn * xn + yn * yn
        rad = 1.0 + k1 * r2 + k2 * r2 * r2
        xd, yd = xn * rad, yn * rad
    else:
        xd, yd = xn, yn
    u = float(K_img[0, 0]) * xd + float(K_img[0, 2])
    v = float(K_img[1, 1]) * yd + float(K_img[1, 2])
    return np.column_stack([u, v]), P_cv


def _compute_proj_jac_local(
    P_cv: np.ndarray,
    scale: np.ndarray,
    R_cv: np.ndarray,
    K_img: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
) -> np.ndarray:
    """Analytical projection Jacobian `d(u,v)/d(D_local_unscaled)` of shape `(M, 2, 3)`."""
    fx, fy = float(K_img[0, 0]), float(K_img[1, 1])
    z = np.maximum(P_cv[:, 2], 1e-4)
    inv_z = 1.0 / z
    xn = P_cv[:, 0] * inv_z
    yn = P_cv[:, 1] * inv_z

    if dist_coeffs is not None and (abs(float(dist_coeffs[0])) > 1e-12 or abs(float(dist_coeffs[1])) > 1e-12):
        k1, k2 = float(dist_coeffs[0]), float(dist_coeffs[1])
        r2 = xn * xn + yn * yn
        rad = 1.0 + k1 * r2 + k2 * r2 * r2
        drad = 2.0 * k1 + 4.0 * k2 * r2
        dxd_dxn = rad + drad * xn * xn
        dxd_dyn = drad * xn * yn
        dyd_dxn = dxd_dyn
        dyd_dyn = rad + drad * yn * yn
        Ju_cv = np.stack([
            fx * dxd_dxn * inv_z,
            fx * dxd_dyn * inv_z,
            fx * (-(dxd_dxn * xn + dxd_dyn * yn) * inv_z),
        ], axis=1)
        Jv_cv = np.stack([
            fy * dyd_dxn * inv_z,
            fy * dyd_dyn * inv_z,
            fy * (-(dyd_dxn * xn + dyd_dyn * yn) * inv_z),
        ], axis=1)
    else:
        Ju_cv = np.stack([fx * inv_z, np.zeros_like(z), -fx * xn * inv_z], axis=1)
        Jv_cv = np.stack([np.zeros_like(z), fy * inv_z, -fy * yn * inv_z], axis=1)

    J_cv = np.stack([Ju_cv, Jv_cv], axis=1)
    sc = np.asarray(scale, dtype=np.float64).reshape(1, 1, 3)
    return (J_cv @ R_cv) * sc


def _extract_patches_ncc(
    img_a: np.ndarray, pts_a: np.ndarray, img_b: np.ndarray, pts_b: np.ndarray, half_win: int = 5
) -> np.ndarray:
    """Vectorized `(2*half_win+1)^2` patch NCC score between `pts_a` and `pts_b`."""
    m = len(pts_a)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    h, w = img_a.shape[:2]
    ax = np.round(pts_a[:, 0]).astype(np.int32)
    ay = np.round(pts_a[:, 1]).astype(np.int32)
    bx = np.round(pts_b[:, 0]).astype(np.int32)
    by = np.round(pts_b[:, 1]).astype(np.int32)

    valid = (
        (ax >= half_win) & (ax < w - half_win) & (ay >= half_win) & (ay < h - half_win)
        & (bx >= half_win) & (bx < w - half_win) & (by >= half_win) & (by < h - half_win)
    )
    scores = np.full(m, -1.0, dtype=np.float64)
    if not np.any(valid):
        return scores

    offs = np.arange(-half_win, half_win + 1, dtype=np.int32)
    oy, ox = np.meshgrid(offs, offs, indexing="ij")
    oy = oy.ravel()[None, :]
    ox = ox.ravel()[None, :]

    pa = img_a[ay[valid, None] + oy, ax[valid, None] + ox].astype(np.float32)
    pb = img_b[by[valid, None] + oy, bx[valid, None] + ox].astype(np.float32)
    pa -= pa.mean(axis=1, keepdims=True)
    pb -= pb.mean(axis=1, keepdims=True)
    na = np.linalg.norm(pa, axis=1)
    nb = np.linalg.norm(pb, axis=1)
    denom = na * nb
    ncc = np.where(denom > 1e-4, np.sum(pa * pb, axis=1) / np.maximum(denom, 1e-4), 0.0)
    scores[valid] = ncc.astype(np.float64)
    return scores


def _build_local_tangent_frames(vn: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build unit orthonormal tangent basis `(e1, e2)` perpendicular to vertex normals `vn (M,3)`."""
    n = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)
    ref_x = np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=np.float64), n.shape).copy()
    use_y = np.abs(n[:, 0]) > 0.9
    ref_x[use_y] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = np.cross(n, ref_x)
    e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-8)
    e2 = np.cross(n, e1)
    e2 /= np.maximum(np.linalg.norm(e2, axis=1, keepdims=True), 1e-8)
    return e1, e2


def _build_photometric_templates(
    gray_f32: np.ndarray,
    uv_ref: np.ndarray,
    J_ref: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    vis_ref: np.ndarray,
    half_win: int = 3,
    min_std: float = 2.0,
    grad_xy: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> dict:
    """Precompute Mocha-style zero-mean Inverse Compositional photometric templates & Hessians."""
    h, w = gray_f32.shape[:2]
    if grad_xy is None:
        Ix = cv2.Scharr(gray_f32, cv2.CV_32F, 1, 0) * (1.0 / 32.0)
        Iy = cv2.Scharr(gray_f32, cv2.CV_32F, 0, 1) * (1.0 / 32.0)
    else:
        Ix, Iy = grad_xy

    offs = np.arange(-half_win, half_win + 1, dtype=np.float32)
    gy, gx = np.meshgrid(offs, offs, indexing="ij")
    dx_grid = gx.ravel()  # (P,)
    dy_grid = gy.ravel()  # (P,)

    mx = (uv_ref[:, 0:1].astype(np.float32) + dx_grid[None, :])
    my = (uv_ref[:, 1:2].astype(np.float32) + dy_grid[None, :])

    T_raw = cv2.remap(gray_f32, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    Tx = cv2.remap(Ix, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    Ty = cv2.remap(Iy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    T = T_raw - np.mean(T_raw, axis=1, keepdims=True)
    T_std = np.sqrt(np.mean(T * T, axis=1))

    h00 = np.sum(Tx * Tx, axis=1)
    h01 = np.sum(Tx * Ty, axis=1)
    h11 = np.sum(Ty * Ty, axis=1)
    tr = h00 + h11
    disc = np.sqrt(np.maximum(0.0, (h00 - h11) ** 2 + 4.0 * h01 * h01))
    lam_max = 0.5 * (tr + disc)
    lam_min = 0.5 * (tr - disc)
    ridge = 0.03 * np.maximum(lam_max, 1.0)
    h00_r = h00 + ridge
    h11_r = h11 + ridge
    det_h = h00_r * h11_r - h01 * h01
    det_raw = h00 * h11 - h01 * h01

    inv_det = np.where(det_h > 1e-6, 1.0 / np.maximum(det_h, 1e-6), 0.0)
    H_inv = np.empty((len(uv_ref), 2, 2), dtype=np.float32)
    H_inv[:, 0, 0] = (h11_r * inv_det).astype(np.float32)
    H_inv[:, 0, 1] = (-h01 * inv_det).astype(np.float32)
    H_inv[:, 1, 0] = (-h01 * inv_det).astype(np.float32)
    H_inv[:, 1, 1] = (h00_r * inv_det).astype(np.float32)

    in_b = (
        (uv_ref[:, 0] >= half_win + 1) & (uv_ref[:, 0] < w - half_win - 1)
        & (uv_ref[:, 1] >= half_win + 1) & (uv_ref[:, 1] < h - half_win - 1)
    )
    valid = (
        vis_ref
        & in_b
        & (T_std > float(min_std))
        & (det_raw > 5e-3)
        & (lam_min >= 0.035 * np.maximum(lam_max, 1e-6))
    )

    # Local 2D surface-tangent projection basis B_ref = [J_ref @ e1, J_ref @ e2]
    b1 = np.einsum("mki,mi->mk", J_ref, e1)
    b2 = np.einsum("mki,mi->mk", J_ref, e2)
    B_ref = np.stack([b1, b2], axis=2)  # (M, 2, 2)
    det_b = B_ref[:, 0, 0] * B_ref[:, 1, 1] - B_ref[:, 0, 1] * B_ref[:, 1, 0]
    good_b = np.abs(det_b) > 1e-4
    B_ref_inv = np.broadcast_to(np.eye(2, dtype=np.float64), B_ref.shape).copy()
    if np.any(good_b):
        idb = 1.0 / det_b[good_b]
        B_ref_inv[good_b, 0, 0] = B_ref[good_b, 1, 1] * idb
        B_ref_inv[good_b, 0, 1] = -B_ref[good_b, 0, 1] * idb
        B_ref_inv[good_b, 1, 0] = -B_ref[good_b, 1, 0] * idb
        B_ref_inv[good_b, 1, 1] = B_ref[good_b, 0, 0] * idb

    return {
        "T": T.astype(np.float32),
        "T_std": T_std.astype(np.float32),
        "Tx": Tx.astype(np.float32),
        "Ty": Ty.astype(np.float32),
        "H_inv": H_inv,
        "B_ref_inv": B_ref_inv.astype(np.float32),
        "valid": valid,
        "dx_grid": dx_grid,
        "dy_grid": dy_grid,
        "half_win": int(half_win),
        "min_std": float(min_std),
    }


def _refine_photometric_ic(
    gray_next_f32: np.ndarray,
    uv_init: np.ndarray,
    J_next: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    tpl: dict,
    vis_mask: np.ndarray,
    occ_next: Optional[np.ndarray] = None,
    iters: int = 3,
    max_step_px: float = 3.5,
    min_zncc: float = 0.72,
    max_total_px: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Vectorized Direct Photometric Inverse Compositional alignment (Mocha-style)."""
    m_all = len(uv_init)
    uv_out = uv_init.copy()
    conf_out = np.zeros(m_all, dtype=np.float64)
    cand_ids = np.where(vis_mask & tpl["valid"])[0]
    if len(cand_ids) == 0:
        return uv_out, conf_out, 0

    h, w = gray_next_f32.shape[:2]
    hw = float(tpl["half_win"])
    dx_g = tpl["dx_grid"][None, :]
    dy_g = tpl["dy_grid"][None, :]
    p_cnt = float(dx_g.shape[1])

    T = tpl["T"][cand_ids]
    T_std = tpl["T_std"][cand_ids]
    Tx = tpl["Tx"][cand_ids]
    Ty = tpl["Ty"][cand_ids]
    H_inv = tpl["H_inv"][cand_ids]
    B_ref_inv = tpl["B_ref_inv"][cand_ids]

    # Perspective-correct 2D local affine warp W = B_next @ B_ref_inv
    bn1 = np.einsum("mki,mi->mk", J_next[cand_ids], e1[cand_ids])
    bn2 = np.einsum("mki,mi->mk", J_next[cand_ids], e2[cand_ids])
    B_next = np.stack([bn1, bn2], axis=2).astype(np.float32)
    W = np.einsum("mij,mjk->mik", B_next, B_ref_inv)
    det_w = W[:, 0, 0] * W[:, 1, 1] - W[:, 0, 1] * W[:, 1, 0]
    frob_w = np.sqrt(np.sum(W * W, axis=(1, 2)))
    bad_w = (det_w < 0.35) | (det_w > 2.8) | (frob_w > 3.5) | (~np.isfinite(det_w))
    if np.any(bad_w):
        W[bad_w] = np.eye(2, dtype=np.float32)

    off_x = W[:, 0, 0:1] * dx_g + W[:, 0, 1:2] * dy_g
    off_y = W[:, 1, 0:1] * dx_g + W[:, 1, 1:2] * dy_g

    uv_cur = uv_init[cand_ids].astype(np.float32).copy()
    uv_init_c = uv_cur.copy()
    max_step = float(max_step_px)
    max_total = float(max_total_px) if max_total_px is not None else 1.8 * max_step
    min_std_cur = max(1.0, 0.75 * float(tpl.get("min_std", 2.0)))
    zncc_init = np.full(len(cand_ids), -1.0, dtype=np.float32)

    for it_ic in range(max(1, int(iters))):
        mx = uv_cur[:, 0:1] + off_x
        my = uv_cur[:, 1:2] + off_y
        I_raw = cv2.remap(gray_next_f32, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        I_z = I_raw - np.mean(I_raw, axis=1, keepdims=True)
        I_std = np.sqrt(np.mean(I_z * I_z, axis=1))
        if it_ic == 0:
            denom0 = p_cnt * T_std * I_std
            zncc_init = np.where(denom0 > 1e-5, np.sum(T * I_z, axis=1) / np.maximum(denom0, 1e-5), -1.0)
        good_s = I_std > min_std_cur
        if not np.any(good_s):
            break
        gain = np.where(good_s, T_std / np.maximum(I_std, 1e-4), 0.0)
        I_norm = I_z * gain[:, None]
        err = I_norm - T

        b0 = np.sum(Tx * err, axis=1)
        b1 = np.sum(Ty * err, axis=1)
        dp0 = H_inv[:, 0, 0] * b0 + H_inv[:, 0, 1] * b1
        dp1 = H_inv[:, 1, 0] * b0 + H_inv[:, 1, 1] * b1
        du0 = -(W[:, 0, 0] * dp0 + W[:, 0, 1] * dp1)
        du1 = -(W[:, 1, 0] * dp0 + W[:, 1, 1] * dp1)
        step_n = np.sqrt(du0 * du0 + du1 * du1)
        cl = np.where(step_n > max_step, max_step / np.maximum(step_n, 1e-6), 1.0)
        cl = np.where(good_s & np.isfinite(step_n), cl, 0.0)
        uv_cur[:, 0] += du0 * cl
        uv_cur[:, 1] += du1 * cl
        tot_dx = uv_cur[:, 0] - uv_init_c[:, 0]
        tot_dy = uv_cur[:, 1] - uv_init_c[:, 1]
        tot_d = np.sqrt(tot_dx * tot_dx + tot_dy * tot_dy)
        tot_cl = np.where(tot_d > max_total, max_total / np.maximum(tot_d, 1e-6), 1.0)
        uv_cur[:, 0] = uv_init_c[:, 0] + tot_dx * tot_cl
        uv_cur[:, 1] = uv_init_c[:, 1] + tot_dy * tot_cl

    # Final ZNCC quality check at converged warped locations
    mx = uv_cur[:, 0:1] + off_x
    my = uv_cur[:, 1:2] + off_y
    I_fin = cv2.remap(gray_next_f32, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    I_z = I_fin - np.mean(I_fin, axis=1, keepdims=True)
    I_std = np.sqrt(np.mean(I_z * I_z, axis=1))
    denom = p_cnt * T_std * I_std
    zncc = np.where(denom > 1e-5, np.sum(T * I_z, axis=1) / np.maximum(denom, 1e-5), -1.0)
    total_shift = np.sqrt((uv_cur[:, 0] - uv_init_c[:, 0]) ** 2 + (uv_cur[:, 1] - uv_init_c[:, 1]) ** 2)

    in_b = (
        (uv_cur[:, 0] >= hw) & (uv_cur[:, 0] < w - hw)
        & (uv_cur[:, 1] >= hw) & (uv_cur[:, 1] < h - hw)
    )
    valid_fin = (
        in_b
        & (I_std > min_std_cur)
        & (zncc >= float(min_zncc))
        & (zncc >= zncc_init - 0.01)
        & (total_shift <= max_total + 1e-3)
        & np.isfinite(zncc)
    )
    if occ_next is not None and np.any(valid_fin):
        ux = np.clip(np.round(uv_cur[:, 0]).astype(np.int32), 0, w - 1)
        vy = np.clip(np.round(uv_cur[:, 1]).astype(np.int32), 0, h - 1)
        valid_fin &= occ_next[vy, ux] == 0

    if np.any(valid_fin):
        g_idx = cand_ids[valid_fin]
        uv_out[g_idx] = uv_cur[valid_fin].astype(np.float64)
        conf_out[g_idx] = np.clip((zncc[valid_fin] - min_zncc) / max(1e-4, 1.0 - min_zncc), 0.0, 1.0)
        return uv_out, conf_out, int(len(g_idx))
    return uv_out, conf_out, 0


# ---------------------------------------------------------------------------
# MediaPipe 478 Mapping & DIS Flow
# ---------------------------------------------------------------------------

def _build_ict_warp_landmarks(
    mesh_transform: str,
    tri_idx: np.ndarray,
    tri_face_ids: np.ndarray,
    num_verts: int,
    active_map: np.ndarray,
    excluded_faces: Optional[List[int]],
) -> Optional[dict]:
    """Precompute MediaPipe 478 barycentric mappings restricted to triangles inside `active_ids`."""
    from maya_geotracker import face_reshape

    if not face_reshape.is_reshapable_mesh(mesh_transform):
        return None
    dense_map = face_reshape._get_mesh_dense_landmark_mapping(mesh_transform)
    if dense_map is None:
        return None

    tv = dense_map["tri_verts"]
    tb = dense_map["tri_bary"]
    mp_idx = dense_map["mp_indices"]
    lm_w = dense_map["weights"].astype(np.float64).copy()
    is_expr = dense_map["is_expr_sens"]
    is_contour = dense_map["is_contour"]

    lm_excl = np.zeros(len(tv), dtype=bool)
    if excluded_faces and len(tri_idx) > 0:
        excl_set = set(int(f) for f in excluded_faces)
        excl_vert = np.zeros(num_verts, dtype=bool)
        for t_row, fid in zip(tri_idx, tri_face_ids):
            if int(fid) in excl_set:
                excl_vert[t_row[0]] = True
                excl_vert[t_row[1]] = True
                excl_vert[t_row[2]] = True
        lm_excl = excl_vert[tv[:, 0]] & excl_vert[tv[:, 1]] & excl_vert[tv[:, 2]]

    sub_tv = active_map[tv]
    in_active = np.any(sub_tv >= 0, axis=1) & (~lm_excl)
    if not np.any(in_active):
        return None

    base_mult = np.where(is_expr, 4.5, np.where(is_contour, 0.18, 0.85))
    lm_w_eff = lm_w * base_mult

    return {
        "backend": str(dense_map.get("backend", "MP478")),
        "tv": tv[in_active],
        "sub_tv": sub_tv[in_active],
        "tb": tb[in_active],
        "mp_indices": mp_idx[in_active],
        "lm_w": lm_w_eff[in_active],
    }


def _create_dis_flow() -> object:
    """Create tuned DIS Optical Flow solver for tight face/surface ROIs."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    dis.setVariationalRefinementIterations(5)
    return dis


# ---------------------------------------------------------------------------
# Sparse SPD Gauss-Newton Solver (1-ring Graph Laplacian + Jacobi-CG + Viewing-Ray Depth)
# ---------------------------------------------------------------------------

def _solve_sparse_warp_step(
    V_base_sub: np.ndarray,
    vn_sub: np.ndarray,
    w_sub: np.ndarray,
    scale: np.ndarray,
    R_next: np.ndarray,
    t_next: np.ndarray,
    K_next: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
    D_prev_sub: np.ndarray,
    obs_uv: np.ndarray,
    obs_conf: np.ndarray,
    max_disp_px: float,
    lm_sub_tv: Optional[np.ndarray],
    lm_tb: Optional[np.ndarray],
    lm_obs_uv: Optional[np.ndarray],
    lm_wt: Optional[np.ndarray],
    LtL_sub: sp.csr_matrix,
    lam_lap: float,
    lam_nrm: float,
    lam_temp: float,
    lam_rest: float,
    uv_prev_sub: Optional[np.ndarray] = None,
    img_scale: float = 1.0,
    gn_iters: int = 3,
) -> np.ndarray:
    """Sparse SPD Gauss-Newton solver (Jacobi-preconditioned CG) for `D_sub (M_sub, 3)`."""
    m_sub = len(V_base_sub)
    n_dof = 3 * m_sub
    D = D_prev_sub.copy()

    uv_base, P_cv_base = _project_points_cv(V_base_sub, scale, R_next, t_next, K_next, dist_coeffs)
    J_base = _compute_proj_jac_local(P_cv_base, scale, R_next, K_next, dist_coeffs)
    j_norms = np.sqrt(np.sum(J_base * J_base, axis=(1, 2)))
    med_j = float(np.median(j_norms[w_sub > 0.2])) if np.any(w_sub > 0.2) else float(np.median(j_norms))
    j2 = float(max(med_j, 4.0) ** 2)

    l_lap = float(lam_lap) * j2
    l_nrm = float(lam_nrm) * j2
    l_depth_abs = 0.04 * j2
    l_depth_rel = 0.55 * j2
    l_tmp = float(lam_temp) * j2
    l_rst = float(lam_rest) * j2
    l_pin = 20.0 * j2

    pin_diag = ((1.0 - w_sub) ** 2) * l_pin
    diag_base = pin_diag + l_tmp + l_rst

    A_lap = sp.kron(LtL_sub * l_lap, sp.eye(3, format="csr"), format="csr")
    v_ray_cv = P_cv_base / np.maximum(np.linalg.norm(P_cv_base, axis=1, keepdims=True), 1e-6)
    v_ray_loc = v_ray_cv @ R_next
    v_ray_loc /= np.maximum(np.linalg.norm(v_ray_loc, axis=1, keepdims=True), 1e-8)
    vv = np.einsum("mi,mj->mij", v_ray_loc, v_ray_loc)
    nn = (
        np.einsum("mi,mj->mij", vn_sub, vn_sub) * l_nrm
        + vv * (l_depth_abs + l_depth_rel)
    )
    idx_m = np.arange(m_sub, dtype=np.int32)
    r_blk = np.repeat(3 * idx_m[:, None] + np.arange(3)[None, :], 3, axis=1).ravel()
    c_blk = np.tile(3 * idx_m[:, None] + np.arange(3)[None, :], (1, 3)).ravel()
    A_nrm = sp.csr_matrix((nn.ravel(), (r_blk, c_blk)), shape=(n_dof, n_dof))
    A_diag = sp.diags(np.repeat(diag_base, 3), format="csr")
    A_static = (A_lap + A_nrm + A_diag).tocsr()
    rhs_depth_rel = np.einsum("mij,mj->mi", vv * l_depth_rel, D_prev_sub)
    rhs_static = (l_tmp * D_prev_sub + rhs_depth_rel).ravel()

    has_flow = obs_conf > 1e-4
    step_lim = float(max_disp_px) * max(1.0, float(img_scale))
    total_lim = 3.0 * step_lim
    uv_anchor = uv_prev_sub if uv_prev_sub is not None else uv_base
    duv_step = obs_uv - uv_anchor
    duv_step_mag = np.linalg.norm(duv_step, axis=1, keepdims=True)
    step_scale = np.where(duv_step_mag > step_lim, step_lim / np.maximum(duv_step_mag, 1e-8), 1.0)
    obs_uv_step = uv_anchor + duv_step * step_scale
    duv_tot = obs_uv_step - uv_base
    duv_tot_mag = np.linalg.norm(duv_tot, axis=1, keepdims=True)
    tot_scale = np.where(duv_tot_mag > total_lim, total_lim / np.maximum(duv_tot_mag, 1e-8), 1.0)
    obs_uv_clamped = uv_base + duv_tot * tot_scale
    flow_base_wt = w_sub * obs_conf * has_flow.astype(np.float64)

    has_lm = (
        lm_sub_tv is not None
        and lm_tb is not None
        and lm_obs_uv is not None
        and lm_wt is not None
        and len(lm_sub_tv) > 0
    )

    for it in range(max(2, int(gn_iters))):
        P_cur = V_base_sub + D
        uv_cur, P_cv_cur = _project_points_cv(P_cur, scale, R_next, t_next, K_next, dist_coeffs)
        J_cur = _compute_proj_jac_local(P_cv_cur, scale, R_next, K_next, dist_coeffs)

        r_flow = obs_uv_clamped - uv_cur
        if it == 0:
            rob_w = np.ones(m_sub, dtype=np.float64)
        else:
            r_norm = np.linalg.norm(r_flow, axis=1)
            delta_h = 6.0
            rob_w = np.where(r_norm > delta_h, delta_h / np.maximum(r_norm, 1e-8), 1.0)

        wf = flow_base_wt * rob_w
        JtJ_flow = np.einsum("m,mki,mkj->mij", wf, J_cur, J_cur)
        target_lin = r_flow + np.einsum("mki,mi->mk", J_cur, D)
        Jtr_flow = np.einsum("m,mki,mk->mi", wf, J_cur, target_lin)

        A_flow = sp.csr_matrix((JtJ_flow.ravel(), (r_blk, c_blk)), shape=(n_dof, n_dof))
        A_tot = A_static + A_flow
        b_tot = rhs_static + Jtr_flow.ravel()

        if has_lm:
            n_lm = len(lm_sub_tv)
            lm_rows_r = []
            lm_rows_c = []
            lm_rows_v = []

            P_lm = np.zeros((n_lm, 3), dtype=np.float64)
            for c_i in range(3):
                vid_c = lm_sub_tv[:, c_i]
                safe_c = np.maximum(vid_c, 0)
                mask_c = (vid_c >= 0).astype(np.float64)[:, None]
                P_lm += lm_tb[:, c_i:c_i + 1] * mask_c * (V_base_sub[safe_c] + D[safe_c])
            uv_lm, P_cv_lm = _project_points_cv(P_lm, scale, R_next, t_next, K_next, dist_coeffs)
            J_lm = _compute_proj_jac_local(P_cv_lm, scale, R_next, K_next, dist_coeffs)

            r_lm = lm_obs_uv - uv_lm
            r_lm_norm = np.linalg.norm(r_lm, axis=1)
            lm_valid = (lm_wt > 1e-4) & (r_lm_norm < total_lim)
            if np.any(lm_valid):
                d_h_lm = 8.0 if it > 0 else 16.0
                rob_lm = np.where(r_lm_norm > d_h_lm, d_h_lm / np.maximum(r_lm_norm, 1e-8), 1.0)
                sw_lm = np.sqrt(np.where(lm_valid, lm_wt * rob_lm, 0.0))

                all_in = np.all(lm_sub_tv >= 0, axis=1) & lm_valid
                if np.any(all_in):
                    idxs = np.where(all_in)[0]
                    k_cnt = len(idxs)
                    sub_t = lm_sub_tv[idxs]
                    tb_t = lm_tb[idxs]
                    J_t = J_lm[idxs]
                    sw_t = sw_lm[idxs]
                    D_lm_cur = (
                        tb_t[:, 0:1] * D[sub_t[:, 0]]
                        + tb_t[:, 1:2] * D[sub_t[:, 1]]
                        + tb_t[:, 2:3] * D[sub_t[:, 2]]
                    )
                    tgt_lm = (r_lm[idxs] + np.einsum("kmi,ki->km", J_t, D_lm_cur)) * sw_t[:, None]

                    row_u = 2 * np.arange(k_cnt, dtype=np.int32)
                    row_v = row_u + 1
                    for v_slot in range(3):
                        vc = sub_t[:, v_slot]
                        bc = tb_t[:, v_slot] * sw_t
                        Ju_b = J_t[:, 0, :] * bc[:, None]
                        Jv_b = J_t[:, 1, :] * bc[:, None]
                        for ax in range(3):
                            lm_rows_r.append(row_u)
                            lm_rows_c.append(3 * vc + ax)
                            lm_rows_v.append(Ju_b[:, ax])
                            lm_rows_r.append(row_v)
                            lm_rows_c.append(3 * vc + ax)
                            lm_rows_v.append(Jv_b[:, ax])

                    J_sp = sp.csr_matrix(
                        (np.concatenate(lm_rows_v), (np.concatenate(lm_rows_r), np.concatenate(lm_rows_c))),
                        shape=(2 * k_cnt, n_dof),
                    )
                    A_tot = A_tot + (J_sp.T @ J_sp).tocsr()
                    b_tot = b_tot + (J_sp.T @ tgt_lm.ravel())

        diag_a = np.maximum(A_tot.diagonal(), 1e-8)
        M_inv = spla.LinearOperator((n_dof, n_dof), matvec=lambda v, d=diag_a: v / d)
        x_init = D.ravel()
        try:
            sol_flat, _info = spla.cg(A_tot, b_tot, x0=x_init, M=M_inv, rtol=5e-4, maxiter=150)
        except TypeError:
            sol_flat, _info = spla.cg(A_tot, b_tot, x0=x_init, M=M_inv, tol=5e-4, maxiter=150)
        if np.all(np.isfinite(sol_flat)):
            D = sol_flat.reshape(m_sub, 3)
        else:
            break

    D[w_sub <= 1e-4] = 0.0
    return D


# ---------------------------------------------------------------------------
# Auto-Adaptive SVD Baker & Lossless Geometry Cache (.mcx) Baker
# ---------------------------------------------------------------------------

def _filter_spatial_flow_outliers(
    uv_obs: np.ndarray,
    uv_f2f: np.ndarray,
    uv_tracked_prev: np.ndarray,
    conf: np.ndarray,
    w_sub: np.ndarray,
    A_sub: sp.csr_matrix,
    ic_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Detect and suppress isolated 2D flow/IC pops that disagree with 1-ring neighbors."""
    out_uv = uv_obs.copy()
    out_conf = conf.copy()
    total_pops = 0
    sc = max(1.0, float(ic_scale))
    duv_f2f = uv_f2f - uv_tracked_prev

    for _ in range(2):
        duv_obs = out_uv - uv_tracked_prev
        cw = np.where((out_conf > 0.1) & (w_sub > 1e-3), np.minimum(out_conf, 1.5), 0.0)
        nbr_w = A_sub @ cw
        has_nbr = nbr_w > 1e-4
        nbr_mean = (A_sub @ (duv_obs * cw[:, None])) / np.maximum(nbr_w[:, None], 1e-6)
        diff2 = np.sum((duv_obs - nbr_mean) ** 2, axis=1)
        nbr_spread = np.sqrt(np.maximum(0.0, (A_sub @ (diff2 * cw)) / np.maximum(nbr_w, 1e-6)))
        if np.any(has_nbr):
            med_sp = float(np.median(nbr_spread[has_nbr]))
            nbr_spread = np.minimum(nbr_spread, max(2.5 * sc, 2.5 * med_sp))
        dev_obs = np.linalg.norm(duv_obs - nbr_mean, axis=1)
        is_pop = has_nbr & (out_conf > 0.0) & (dev_obs > np.maximum(2.8 * sc, 2.6 * nbr_spread + 1.2 * sc))
        if not np.any(is_pop):
            break
        total_pops += int(np.sum(is_pop))
        dev_f2f = np.linalg.norm(duv_f2f - nbr_mean, axis=1)
        f2f_ok = is_pop & (dev_f2f < np.maximum(2.2 * sc, 2.0 * nbr_spread + 1.0 * sc))
        out_uv[f2f_ok] = uv_f2f[f2f_ok]
        out_conf[f2f_ok] = np.minimum(out_conf[f2f_ok], 0.75)
        bad_both = is_pop & (~f2f_ok)
        out_conf[bad_both] = 0.0

    return out_uv, out_conf, total_pops


def _despike_temporal_trajectories(
    D_frames: np.ndarray,
    frames: List[int],
    pinned_frames: Optional[List[int]],
    edge_len_sub: np.ndarray,
) -> np.ndarray:
    """Remove isolated 1-frame vertex jumps while keeping smooth motion & pinned frames intact."""
    n_t = len(D_frames)
    D_work = D_frames.astype(np.float64).copy()
    if n_t < 3 or len(edge_len_sub) != D_frames.shape[1]:
        return D_work

    pin_set = {int(pf) for pf in (pinned_frames or [])}
    el = np.maximum(edge_len_sub, 1e-4)
    for _ in range(2):
        any_fix = False
        for t in range(1, n_t - 1):
            if int(frames[t]) in pin_set:
                continue
            D_mid = 0.5 * (D_work[t - 1] + D_work[t + 1])
            dev = np.linalg.norm(D_work[t] - D_mid, axis=1)
            span = np.linalg.norm(D_work[t + 1] - D_work[t - 1], axis=1)
            thresh = np.maximum(0.35 * el, 1.8 * span + 0.15 * el)
            pop = dev > thresh
            if np.any(pop):
                D_work[t, pop] = D_mid[pop]
                any_fix = True
        if not any_fix:
            break
    return D_work


def _apply_temporal_smooth_with_pins(
    D_frames: np.ndarray,
    frames: List[int],
    pinned_frames: Optional[List[int]],
    smooth_window: int = 5,
) -> np.ndarray:
    """Savitzky-Golay smooth `D_frames (T, M, 3)` while keeping pinned frames exact."""
    n_t, m_sub, _ = D_frames.shape
    D_work = D_frames.astype(np.float64).copy()
    if smooth_window >= 3 and n_t >= 5:
        win = int(smooth_window)
        if win % 2 == 0:
            win += 1
        win = max(3, min(win, n_t if n_t % 2 == 1 else n_t - 1))
        poly = min(2, win - 1)
        flat = D_work.reshape(n_t, -1)
        flat = savgol_filter(flat, window_length=win, polyorder=poly, axis=0)
        D_work = flat.reshape(n_t, m_sub, 3)

    if pinned_frames:
        f_to_i = {int(f): i for i, f in enumerate(frames)}
        for pf in pinned_frames:
            idx = f_to_i.get(int(pf))
            if idx is not None:
                D_work[idx] = D_frames[idx]
    return D_work


def bake_warp_to_blendshape(
    mesh_transform: str,
    frames: List[int],
    D_frames: np.ndarray,
    active_ids: np.ndarray,
    ref_frame: int,
    pinned_frames: Optional[List[int]] = None,
    smooth_window: int = 5,
    variance_keep: float = 0.9999,
    target_max_err_cm: float = 0.005,
    max_modes: int = 120,
) -> Tuple[bool, str, Optional[str], int, float]:
    """Smooth `D_frames`, compress via Auto-Adaptive SVD, bake to `geoTrack_surfaceWarpBS`."""
    n_t, m_sub, _ = D_frames.shape
    if n_t < 2 or m_sub == 0:
        return False, "No deformation frames to bake.", None, 0, 0.0

    pin_list = list(pinned_frames or [])
    if int(ref_frame) in frames and int(ref_frame) not in pin_list:
        pin_list.append(int(ref_frame))

    D_despiked = D_frames
    try:
        _V0_e, _tri_e, _fids_e = _get_mesh_verts_and_tris(mesh_transform)
        edge_len_sub = _compute_vertex_rest_edge_lengths(_V0_e, _tri_e)[active_ids]
        D_despiked = _despike_temporal_trajectories(D_frames, frames, pin_list, edge_len_sub)
    except Exception:
        D_despiked = D_frames

    D_work = _apply_temporal_smooth_with_pins(D_despiked, frames, pin_list, smooth_window=smooth_window)
    ref_idx = frames.index(int(ref_frame)) if int(ref_frame) in frames else None
    ref_is_zero = ref_idx is not None and float(np.max(np.abs(D_frames[ref_idx]))) < 1e-7
    if ref_is_zero:
        D_work[ref_idx] = 0.0

    X = D_work.reshape(n_t, m_sub * 3)
    energy_total = float(np.sum(X * X))
    if energy_total < 1e-10:
        return False, "Tracked warp deformation is effectively zero.", None, 0, 0.0

    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    cum_var = np.cumsum(S * S) / energy_total
    r_var = int(np.searchsorted(cum_var, float(variance_keep)) + 1)
    r_cap = min(len(S), int(max_modes))
    r_keep = max(1, min(r_var, r_cap))

    # Auto-Adaptive SVD: increase mode count until max vertex error <= target_max_err_cm
    lossless_mode = float(target_max_err_cm) <= 0.0
    max_recon_err = 0.0
    if lossless_mode:
        r_keep = r_cap
        X_rec = (U[:, :r_keep] * S[:r_keep]) @ Vt[:r_keep]
        diff_pts = (X_rec - X).reshape(n_t, m_sub, 3)
        max_recon_err = float(np.max(np.linalg.norm(diff_pts, axis=2)))
    else:
        while True:
            X_rec = (U[:, :r_keep] * S[:r_keep]) @ Vt[:r_keep]
            diff_pts = (X_rec - X).reshape(n_t, m_sub, 3)
            max_recon_err = float(np.max(np.linalg.norm(diff_pts, axis=2)))
            if max_recon_err <= float(target_max_err_cm) or r_keep >= r_cap:
                break
            r_keep = min(r_cap, r_keep + max(2, (r_cap - r_keep + 3) // 4))

    modes_delta: List[np.ndarray] = []
    mode_weights: List[np.ndarray] = []
    for k in range(r_keep):
        c_k = U[:, k] * S[k]
        max_abs = float(np.max(np.abs(c_k)))
        if max_abs < 1e-6:
            continue
        delta_k = Vt[k].reshape(m_sub, 3) * max_abs
        w_k = c_k / max_abs
        if ref_is_zero:
            w_k[ref_idx] = 0.0
        modes_delta.append(delta_k)
        mode_weights.append(w_k)

    r_actual = len(modes_delta)
    if r_actual == 0:
        return False, "All SVD warp modes were below numerical threshold.", None, 0, 0.0

    # Remove any old warp blendShape OR cache nodes
    old_bs = find_warp_blendshape(mesh_transform)
    if old_bs and cmds.objExists(old_bs):
        cmds.delete(old_bs)
    _delete_warp_cache_nodes(mesh_transform)

    saved_time = int(round(cmds.currentTime(query=True)))
    tmp_meshes: List[str] = []
    target_names: List[str] = []
    bs_node: Optional[str] = None
    try:
        eval_f = int(ref_frame) if ref_idx is not None else int(frames[0])
        cmds.currentTime(eval_f, edit=True)
        V_cur, _tri, _fids = _get_mesh_verts_and_tris(mesh_transform)

        for k in range(r_actual):
            t_name = f"warpMode_{k:02d}"
            dup = cmds.duplicate(mesh_transform, name=f"__gt_warp_{t_name}")[0]
            dup_dag = camera_utils.get_mesh_shape_dag(dup)
            fn_dup = om2.MFnMesh(dup_dag)
            pts_new = V_cur.copy()
            pts_new[active_ids] += modes_delta[k]
            mp_arr = om2.MPointArray([
                om2.MPoint(float(p[0]), float(p[1]), float(p[2])) for p in pts_new
            ])
            fn_dup.setPoints(mp_arr, om2.MSpace.kObject)
            tmp_meshes.append(dup)
            target_names.append(t_name)

        # IMPORTANT: Do NOT pass frontOfChain=True so warp evaluates AFTER geoTrack_faceBS
        bs_node = cmds.blendShape(*tmp_meshes, mesh_transform, name=WARP_BS_NAME)[0]
        for k, t_name in enumerate(target_names):
            try:
                cmds.aliasAttr(t_name, f"{bs_node}.w[{k}]")
            except Exception:
                pass
        for k, t_name in enumerate(target_names):
            wk = mode_weights[k]
            for f_i, f_num in enumerate(frames):
                cmds.setKeyframe(bs_node, attribute=t_name, time=int(f_num), value=float(wk[f_i]))
        cmds.setAttr(f"{bs_node}.envelope", 1.0)
    finally:
        for tm in tmp_meshes:
            if cmds.objExists(tm):
                try:
                    cmds.delete(tm)
                except Exception:
                    pass
        try:
            cmds.currentTime(saved_time, edit=True)
        except Exception:
            pass

    state = state_mod.GeoTrackerState.instance()
    state.mesh_warp_node = bs_node or ""
    state.save_to_scene()
    state.notify()
    mode_label = "Lossless Full-Rank" if lossless_mode else "Auto-Adaptive SVD"
    msg = (
        f"Baked '{bs_node}' ({mode_label}: {r_actual} modes, {len(frames)} frames, "
        f"max recon err = {max_recon_err:.4f} cm)."
    )
    return True, msg, bs_node, r_actual, max_recon_err


def bake_warp_result(
    mesh_transform: str,
    frames: List[int],
    D_frames: np.ndarray,
    active_ids: np.ndarray,
    ref_frame: int,
    pinned_frames: Optional[List[int]] = None,
    smooth_window: int = 5,
    bake_mode: str = "adaptive_svd",
) -> Tuple[bool, str, Optional[str], int, float]:
    """Dispatch bake to either Auto-Adaptive SVD (<= 0.005 cm) or Lossless Full-Rank (0.0000 cm)."""
    if bake_mode in ("lossless", "geom_cache"):
        return bake_warp_to_blendshape(
            mesh_transform=mesh_transform,
            frames=frames,
            D_frames=D_frames,
            active_ids=active_ids,
            ref_frame=ref_frame,
            pinned_frames=pinned_frames,
            smooth_window=smooth_window,
            variance_keep=1.0,
            target_max_err_cm=0.0,
            max_modes=len(frames),
        )
    return bake_warp_to_blendshape(
        mesh_transform=mesh_transform,
        frames=frames,
        D_frames=D_frames,
        active_ids=active_ids,
        ref_frame=ref_frame,
        pinned_frames=pinned_frames,
        smooth_window=smooth_window,
        variance_keep=0.9999,
        target_max_err_cm=0.005,
        max_modes=120,
    )


# ---------------------------------------------------------------------------
# Warp Keyframes & Bidirectional Sculpt-and-Refine (AdjustTrack)
# ---------------------------------------------------------------------------

def _zero_mesh_tweaks(mesh_transform: str) -> None:
    """Zero any `.pnts[*]` tweaks on the mesh shape and upstream `tweak` deformers."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return
    try:
        mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
        shape = mesh_dag.fullPathName()
        idxs = cmds.getAttr(f"{shape}.pnts", multiIndices=True) or []
        for i in idxs:
            try:
                val = cmds.getAttr(f"{shape}.pnts[{i}]")[0]
                if abs(val[0]) > 1e-8 or abs(val[1]) > 1e-8 or abs(val[2]) > 1e-8:
                    cmds.setAttr(f"{shape}.pnts[{i}]", 0.0, 0.0, 0.0, type="double3")
            except Exception:
                pass
    except Exception:
        pass
    try:
        hist = cmds.listHistory(mesh_transform, pruneDagObjects=True) or []
        for node in hist:
            nt = cmds.nodeType(node)
            if nt == "tweak":
                p_idxs = cmds.getAttr(f"{node}.plist[0].controlPoints", multiIndices=True) or []
                for i in p_idxs:
                    try:
                        val = cmds.getAttr(f"{node}.plist[0].controlPoints[{i}]")[0]
                        if abs(val[0]) > 1e-8 or abs(val[1]) > 1e-8 or abs(val[2]) > 1e-8:
                            cmds.setAttr(f"{node}.plist[0].controlPoints[{i}]", 0.0, 0.0, 0.0, type="double3")
                    except Exception:
                        pass
            elif nt == "polyTweak":
                for attr_name in ("tweak", "inputTweak"):
                    if not cmds.objExists(f"{node}.{attr_name}"):
                        continue
                    try:
                        t_idxs = cmds.getAttr(f"{node}.{attr_name}", multiIndices=True) or []
                        for i in t_idxs:
                            try:
                                val = cmds.getAttr(f"{node}.{attr_name}[{i}]")[0]
                                if abs(val[0]) > 1e-8 or abs(val[1]) > 1e-8 or abs(val[2]) > 1e-8:
                                    cmds.setAttr(f"{node}.{attr_name}[{i}]", 0.0, 0.0, 0.0, type="double3")
                            except Exception:
                                pass
                    except Exception:
                        pass
                try:
                    cmds.delete(node)
                except Exception:
                    pass
    except Exception:
        pass


def launch_sculpt_brush(mesh_transform: str, mode: str = "Grab") -> Tuple[bool, str]:
    """Activate Maya's native Sculpting Brush (`Grab`, `Smooth`, or `Relax`) on `mesh_transform`."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False, "Select a valid Target Mesh first."

    mode_map = {
        "grab": ("Grab", "SetMeshGrabTool;"),
        "smooth": ("Smooth", "SetMeshSmoothTool;"),
        "relax": ("Relax", "SetMeshRelaxTool;"),
    }
    mode_clean, mel_cmd = mode_map.get(str(mode or "Grab").strip().lower(), ("Grab", "SetMeshGrabTool;"))
    try:
        cmds.selectMode(object=True)
        cmds.select(mesh_transform, replace=True)
        mel.eval(mel_cmd)
        cur_ctx = cmds.currentCtx()
        if cur_ctx and hasattr(cmds, "sculptMeshCacheCtx") and cmds.sculptMeshCacheCtx(cur_ctx, exists=True):
            try:
                cmds.sculptMeshCacheCtx(cur_ctx, edit=True, mirror=0)
            except Exception:
                pass
            try:
                cmds.sculptMeshCacheCtx(cur_ctx, edit=True, useScreenSpace=True)
            except Exception:
                pass
        return True, (
            f"{mode_clean} Sculpt Brush active on '{mesh_transform}'. "
            "Drag to sculpt (B+Drag resize, M+Drag strength, Shift+Drag smooth), then click 'Mark Warp Key'."
        )
    except Exception as exc:
        return False, f"Failed to launch {mode_clean} Sculpt Brush: {exc}"


def exit_sculpt_brush() -> Tuple[bool, str]:
    """Return Maya from Sculpt Brush back to the standard Object Select Tool."""
    try:
        cmds.selectMode(object=True)
        cmds.setToolTo("selectSuperContext")
    except Exception:
        pass
    return True, "Exited Sculpt Brush (Select Tool active)."


def get_warp_keyframes() -> List[int]:
    state = state_mod.GeoTrackerState.instance()
    return sorted(int(f) for f in (getattr(state, "mesh_warp_keyframes", {}) or {}).keys())


def mark_warp_keyframe(mesh_transform: str, frame: Optional[int] = None) -> Tuple[bool, str, int]:
    """Capture current sculpted/deformed vertex delta relative to pure base mesh at `frame`."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False, "Select a valid Target Mesh first.", 0

    state = state_mod.GeoTrackerState.instance()
    f_num = state.current_frame() if frame is None else int(frame)
    saved_time = int(round(cmds.currentTime(query=True)))

    try:
        if saved_time != f_num:
            cmds.currentTime(f_num, edit=True)
        V_sculpted, _tri, _fids = _get_mesh_verts_and_tris(mesh_transform)

        # Zero tweaks cleanly and temporarily disable warp deformers to measure pure V_base(f)
        _zero_mesh_tweaks(mesh_transform)
        saved_plugs = _temporarily_disable_warp(mesh_transform)
        try:
            V_base, _t2, _f2 = _get_mesh_verts_and_tris(mesh_transform)
        finally:
            _restore_warp_plugs(saved_plugs)

        D_key = V_sculpted - V_base
        mags = np.linalg.norm(D_key, axis=1)
        nz = np.where(mags > 1e-4)[0]
        vmap = {
            int(i): [round(float(D_key[i, 0]), 5), round(float(D_key[i, 1]), 5), round(float(D_key[i, 2]), 5)]
            for i in nz
        }
        state.mesh_warp_keyframes[int(f_num)] = vmap

        # Immediate zero-jump visual persistence onto active geoTrack_surfaceWarpBS
        bs = find_warp_blendshape(mesh_transform)
        if bs and cmds.objExists(bs):
            t_name = f"warpKey_F{int(f_num)}"
            existing_tgts = face_tracker.get_blendshape_targets(bs)

            # Resolve true sparse Maya weight index from aliasAttr (never assume dense list index!)
            def _resolve_bs_weight_index(bs_node: str, alias_name: str) -> Optional[int]:
                aliases = cmds.aliasAttr(bs_node, query=True) or []
                for i in range(0, len(aliases) - 1, 2):
                    if aliases[i] == alias_name:
                        plug = aliases[i + 1]
                        if "[" in plug and "]" in plug:
                            try:
                                return int(plug.split("[", 1)[1].split("]", 1)[0])
                            except Exception:
                                pass
                return None

            def _write_bs_target_delta(bs_node: str, weight_idx: int, delta_arr: np.ndarray) -> None:
                """Directly write sparse per-vertex deltas into inputPointsTarget (Parallel-Eval safe!)."""
                item_plug = f"{bs_node}.inputTarget[0].inputTargetGroup[{int(weight_idx)}].inputTargetItem[6000]"
                # Disconnect any leftover inputGeomTarget so Maya always uses our stored delta array
                conns = cmds.listConnections(f"{item_plug}.inputGeomTarget", plugs=True, source=True, destination=False) or []
                for src in conns:
                    try:
                        cmds.disconnectAttr(src, f"{item_plug}.inputGeomTarget")
                    except Exception:
                        pass
                nz_idx = np.where(np.linalg.norm(delta_arr, axis=1) > 1e-6)[0]
                if len(nz_idx) == 0:
                    cmds.setAttr(f"{item_plug}.inputComponentsTarget", 0, type="componentList")
                    cmds.setAttr(f"{item_plug}.inputPointsTarget", 0, type="pointArray")
                    return
                comp_list = [f"vtx[{int(v)}]" for v in nz_idx]
                pts_list = [
                    (float(delta_arr[v, 0]), float(delta_arr[v, 1]), float(delta_arr[v, 2]), 1.0)
                    for v in nz_idx
                ]
                cmds.setAttr(f"{item_plug}.inputComponentsTarget", len(comp_list), *comp_list, type="componentList")
                cmds.setAttr(f"{item_plug}.inputPointsTarget", len(pts_list), *pts_list, type="pointArray")

            idx_t = _resolve_bs_weight_index(bs, t_name) if t_name in existing_tgts else None
            if idx_t is not None:
                # Overwriting an existing Warp Key: measure mesh with ONLY this target off
                old_w = float(cmds.getAttr(f"{bs}.{t_name}"))
                cmds.setAttr(f"{bs}.{t_name}", 0.0)
                V_no_t, _, _ = _get_mesh_verts_and_tris(mesh_transform)
                D_needed = V_sculpted - V_no_t
                cmds.setAttr(f"{bs}.{t_name}", old_w)
                _write_bs_target_delta(bs, idx_t, D_needed)
            else:
                V_bs_now, _t3, _f3 = _get_mesh_verts_and_tris(mesh_transform)
                D_corr = D_key - (V_bs_now - V_base)
                if float(np.max(np.linalg.norm(D_corr, axis=1))) > 1e-4:
                    m_idxs = cmds.getAttr(f"{bs}.w", multiIndices=True) or []
                    next_idx = (max(int(i) for i in m_idxs) + 1) if m_idxs else 0
                    cmds.setAttr(f"{bs}.w[{next_idx}]", 0.0)
                    try:
                        cmds.aliasAttr(t_name, f"{bs}.w[{next_idx}]")
                    except Exception:
                        pass
                    _write_bs_target_delta(bs, next_idx, D_corr)
            if cmds.objExists(f"{bs}.{t_name}"):
                cmds.setKeyframe(bs, attribute=t_name, time=int(f_num) - 1, value=0.0)
                cmds.setKeyframe(bs, attribute=t_name, time=int(f_num), value=1.0)
                cmds.setKeyframe(bs, attribute=t_name, time=int(f_num) + 1, value=0.0)
    finally:
        if int(round(cmds.currentTime(query=True))) != saved_time:
            cmds.currentTime(saved_time, edit=True)

    state.save_to_scene()
    keys = get_warp_keyframes()
    msg = f"Marked Warp Keyframe F{f_num} ({len(vmap)} displaced verts, {len(keys)} key(s) total)."
    state.last_status = msg
    state.notify()
    return True, msg, len(vmap)


def delete_warp_keyframe(mesh_transform: str, frame: Optional[int] = None) -> Tuple[bool, str]:
    """Remove a Warp Keyframe at `frame`."""
    state = state_mod.GeoTrackerState.instance()
    f_num = state.current_frame() if frame is None else int(frame)
    if f_num not in state.mesh_warp_keyframes:
        return False, f"Frame F{f_num} is not a Warp Keyframe."
    state.mesh_warp_keyframes.pop(f_num, None)
    bs = find_warp_blendshape(mesh_transform)
    t_name = f"warpKey_F{f_num}"
    if bs and cmds.objExists(f"{bs}.{t_name}"):
        try:
            cmds.cutKey(bs, attribute=t_name, clear=True)
            cmds.setAttr(f"{bs}.{t_name}", 0.0)
        except Exception:
            pass
    state.save_to_scene()
    msg = f"Removed Warp Keyframe F{f_num} ({len(state.mesh_warp_keyframes)} remaining)."
    state.last_status = msg
    state.notify()
    return True, msg


def clear_warp_keyframes() -> Tuple[bool, str]:
    """Clear all saved Warp Keyframes."""
    state = state_mod.GeoTrackerState.instance()
    state.mesh_warp_keyframes = {}
    state.save_to_scene()
    msg = "Cleared all Warp Keyframes."
    state.last_status = msg
    state.notify()
    return True, msg


# ---------------------------------------------------------------------------
# Post-Track Temporal Smooth & Spatial Relax
# ---------------------------------------------------------------------------

def smooth_surface_warp(
    mesh_transform: str, start_frame: int, end_frame: int, window: int = 5
) -> Tuple[bool, str]:
    """Apply Savitzky-Golay smoothing directly to `geoTrack_surfaceWarpBS` weight curves."""
    bs = find_warp_blendshape(mesh_transform)
    if not bs:
        return False, "No Surface Mesh Warp BlendShape found (switch Bake Mode to Auto-Adaptive SVD)."
    targets = face_tracker.get_blendshape_targets(bs)
    if not targets:
        return False, f"BlendShape '{bs}' has no warp mode targets."

    f0, f1 = min(int(start_frame), int(end_frame)), max(int(start_frame), int(end_frame))
    frames = list(range(f0, f1 + 1))
    n = len(frames)
    if n < 5:
        return False, "Need at least 5 frames to smooth warp."
    win = int(window)
    if win % 2 == 0:
        win += 1
    win = max(3, min(win, n if n % 2 == 1 else n - 1))
    poly = min(2, win - 1)

    with tracker._suspend_viewport_refresh():
        for t in targets:
            plug = f"{bs}.{t}"
            if not cmds.objExists(plug) or cmds.getAttr(plug, lock=True):
                continue
            vals = np.array([float(cmds.getAttr(plug, time=f)) for f in frames], dtype=np.float64)
            smoothed = savgol_filter(vals, window_length=win, polyorder=poly)
            for idx, f in enumerate(frames):
                cmds.setKeyframe(bs, attribute=t, time=f, value=float(smoothed[idx]))
    return True, f"Smoothed {len(targets)} warp mode curve(s) across F{f0}..{f1} (window={win})."


def relax_surface_warp(
    mesh_transform: str, iterations: int = 3, strength: float = 0.45
) -> Tuple[bool, str]:
    """Spatially relax baked `geoTrack_surfaceWarpBS` mode deltas across all frames (no re-track)."""
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return False, "Select a valid Target Mesh first."
    bs = find_warp_blendshape(mesh_transform)
    if not bs:
        return False, "No Surface Mesh Warp BlendShape found (relax requires Auto-Adaptive SVD)."
    targets = face_tracker.get_blendshape_targets(bs)
    if not targets:
        return False, f"BlendShape '{bs}' has no warp mode targets."

    saved_env = get_warp_envelope(mesh_transform)
    saved_keys: Dict[str, Tuple[Optional[List[float]], Optional[List[float]], float]] = {}
    for t in targets:
        plug = f"{bs}.{t}"
        ts = cmds.keyframe(bs, attribute=t, query=True, timeChange=True) or None
        vs = cmds.keyframe(bs, attribute=t, query=True, valueChange=True) or None
        cur_v = float(cmds.getAttr(plug)) if cmds.objExists(plug) else 0.0
        saved_keys[t] = (ts, vs, cur_v)

    try:
        _V0, deltas, _active_mask = face_tracker.extract_blendshape_deltas(mesh_transform, bs, targets)
    except Exception as exc:
        return False, f"Failed to extract warp mode deltas: {exc}"

    _V_cur, tri_idx, _fids = _get_mesh_verts_and_tris(mesh_transform)
    n_verts = len(_V_cur)
    A_norm = _build_row_norm_adjacency(n_verts, tri_idx)
    pin_mask = np.max(np.linalg.norm(deltas, axis=2), axis=0) < 1e-6

    relaxed_deltas = deltas.copy()
    alpha = float(np.clip(strength, 0.05, 0.95))
    iters = max(1, int(iterations))
    for k in range(len(targets)):
        d = relaxed_deltas[k]
        for _ in range(iters):
            d = (1.0 - alpha) * d + alpha * (A_norm @ d)
            d[pin_mask] = 0.0
        relaxed_deltas[k] = d

    saved_time = int(round(cmds.currentTime(query=True)))
    tmp_meshes: List[str] = []
    new_bs: Optional[str] = None
    try:
        with tracker._suspend_viewport_refresh():
            if cmds.objExists(bs):
                cmds.delete(bs)
            V_base_now, _tri2, _f2 = _get_mesh_verts_and_tris(mesh_transform)
            for k, t_name in enumerate(targets):
                dup = cmds.duplicate(mesh_transform, name=f"__gt_warp_rlx_{k:02d}")[0]
                dup_dag = camera_utils.get_mesh_shape_dag(dup)
                fn_dup = om2.MFnMesh(dup_dag)
                pts_new = V_base_now + relaxed_deltas[k]
                fn_dup.setPoints(
                    om2.MPointArray([om2.MPoint(float(p[0]), float(p[1]), float(p[2])) for p in pts_new]),
                    om2.MSpace.kObject,
                )
                tmp_meshes.append(dup)

            new_bs = cmds.blendShape(*tmp_meshes, mesh_transform, name=WARP_BS_NAME)[0]
            for k, t_name in enumerate(targets):
                try:
                    cmds.aliasAttr(t_name, f"{new_bs}.w[{k}]")
                except Exception:
                    pass
            for t_name in targets:
                ts, vs, cur_v = saved_keys[t_name]
                if ts and vs and len(ts) == len(vs):
                    for ti, vi in zip(ts, vs):
                        cmds.setKeyframe(new_bs, attribute=t_name, time=float(ti), value=float(vi))
                else:
                    cmds.setAttr(f"{new_bs}.{t_name}", float(cur_v))
            cmds.setAttr(f"{new_bs}.envelope", float(saved_env))
    finally:
        for tm in tmp_meshes:
            if cmds.objExists(tm):
                try:
                    cmds.delete(tm)
                except Exception:
                    pass
        try:
            cmds.currentTime(saved_time, edit=True)
        except Exception:
            pass

    state = state_mod.GeoTrackerState.instance()
    state.mesh_warp_node = new_bs or ""
    state.save_to_scene()
    state.notify()
    return True, f"Relaxed Surface Mesh Warp across all frames ({len(targets)} modes, {iters}x @ {int(round(alpha * 100))}%)."


# ---------------------------------------------------------------------------
# Shared Tracking Segment Engine (DIS + LK/NCC + Photometric IC + MP478)
# ---------------------------------------------------------------------------

def _track_warp_segment(
    mesh: str,
    cam: str,
    img_plane: str,
    fn_mesh: om2.MFnMesh,
    frames_seq: List[int],
    D_init_sub: np.ndarray,
    active_ids: np.ndarray,
    w_sub: np.ndarray,
    pin_full_mask: np.ndarray,
    tri_idx: np.ndarray,
    A_full: sp.csr_matrix,
    A_norm_full: sp.csr_matrix,
    LtL_sub: sp.csr_matrix,
    lm_info: Optional[dict],
    scale: np.ndarray,
    dist_coeffs: Optional[np.ndarray],
    stiffness_params: Tuple[float, float, float, float, float, int],
    use_ref_anchor: bool,
    use_photometric: bool,
    get_occ_mask: Callable[[int, int, int], Optional[np.ndarray]],
    dis_flow: object,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    A_sub: Optional[sp.csr_matrix] = None,
    edge_len_full: Optional[np.ndarray] = None,
) -> Tuple[bool, Optional[np.ndarray], str]:
    """Track one ordered segment `[f_start, ..., f_end]` starting from `D_init_sub`."""
    from maya_geotracker import face_reshape

    state = state_mod.GeoTrackerState.instance()
    n_seq = len(frames_seq)
    m_sub = len(active_ids)
    n_verts = int(fn_mesh.numVertices)
    lam_lap, lam_nrm, lam_temp, lam_rest, max_disp_px, relax_iters = stiffness_params[:6]

    D_out = np.zeros((n_seq, m_sub, 3), dtype=np.float64)
    D_out[0] = D_init_sub.copy()
    if n_seq < 2:
        return True, D_out, ""

    ref_f = int(frames_seq[0])
    gray_ref, _p_r, err_r = tracker._get_frame_gray_and_pyramid(img_plane, ref_f)
    if gray_ref is None:
        return False, None, err_r or f"Cannot read frame {ref_f}."
    img_h, img_w = gray_ref.shape[:2]
    img_scale = max(float(img_w), float(img_h)) / 1280.0

    cmds.currentTime(ref_f, edit=True)
    V_ref_base = np.asarray(fn_mesh.getPoints(om2.MSpace.kObject), dtype=np.float64)[:, :3].copy()
    V_ref_full = V_ref_base.copy()
    V_ref_full[active_ids] += D_init_sub
    V_ref_sub = V_ref_full[active_ids]
    vn_ref_full = _compute_vertex_normals(V_ref_full, tri_idx)
    vn_ref_sub = vn_ref_full[active_ids]
    R_ref, t_ref = camera_utils.get_object_to_cv_cam(mesh, cam)
    K_ref = tracker.get_image_plate_intrinsics(cam, img_w, img_h)
    uv_ref, Pcv_ref = _project_points_cv(V_ref_sub, scale, R_ref, t_ref, K_ref, dist_coeffs)
    fwd_ref = R_ref[:, 2]
    yaw_ref = float(np.degrees(np.arctan2(fwd_ref[0], -fwd_ref[2])))

    if A_sub is None:
        A_sub = A_full[active_ids][:, active_ids].tocsr()
    if edge_len_full is None:
        edge_len_full = _compute_vertex_rest_edge_lengths(V_ref_base, tri_idx)

    # 2-Stage Coarse-to-Fine Photometric reference templates & tangent basis (11x11 -> 7x7)
    gray_ref_f32 = gray_ref.astype(np.float32)
    tpl_ref_coarse = None
    tpl_ref_fine = None
    e1_ref = e2_ref = None
    if use_photometric:
        J_ref = _compute_proj_jac_local(Pcv_ref, scale, R_ref, K_ref, dist_coeffs)
        e1_ref, e2_ref = _build_local_tangent_frames(vn_ref_sub)
        v_dir_ref = -Pcv_ref / np.maximum(np.linalg.norm(Pcv_ref, axis=1, keepdims=True), 1e-6)
        ndotv_ref = np.sum((vn_ref_sub @ R_ref.T) * v_dir_ref, axis=1)
        vis_ref = (Pcv_ref[:, 2] > 1e-3) & (ndotv_ref > 0.08)
        Ix_ref = cv2.Scharr(gray_ref_f32, cv2.CV_32F, 1, 0) * (1.0 / 32.0)
        Iy_ref = cv2.Scharr(gray_ref_f32, cv2.CV_32F, 0, 1) * (1.0 / 32.0)
        tpl_ref_coarse = _build_photometric_templates(
            gray_ref_f32, uv_ref, J_ref, e1_ref, e2_ref, vis_ref,
            half_win=5, min_std=1.6, grad_xy=(Ix_ref, Iy_ref),
        )
        tpl_ref_fine = _build_photometric_templates(
            gray_ref_f32, uv_ref, J_ref, e1_ref, e2_ref, vis_ref,
            half_win=3, min_std=2.0, grad_xy=(Ix_ref, Iy_ref),
        )

    # Neutral static offset calibration for MediaPipe 478 (calibrated against V_ref_full including D_init!)
    lm_off_norm = None
    if lm_info is not None:
        p_ref_img = tracker.resolve_image_path_for_frame(img_plane, ref_f)
        bgr_ref = cv2.imread(p_ref_img, cv2.IMREAD_COLOR) if p_ref_img else None
        if bgr_ref is not None:
            target_be = str(lm_info.get("backend", "MP478"))
            det_ref = face_reshape.detect_dense_landmarks_with_crop(bgr_ref, preferred_backend=target_be)
            if det_ref is not None and det_ref[4] == target_be:
                bh_r, bw_r = bgr_ref.shape[:2]
                sc_xy_r = np.array([float(img_w) / float(max(1, bw_r)), float(img_h) / float(max(1, bh_r))], dtype=np.float64)
                obs_ref = det_ref[1][lm_info["mp_indices"]] * sc_xy_r
                tv_r = lm_info["tv"]
                tb_r = lm_info["tb"]
                P_lm_ref = (
                    tb_r[:, 0:1] * V_ref_full[tv_r[:, 0]]
                    + tb_r[:, 1:2] * V_ref_full[tv_r[:, 1]]
                    + tb_r[:, 2:3] * V_ref_full[tv_r[:, 2]]
                )
                uv_lm_ref, _ = _project_points_cv(P_lm_ref, scale, R_ref, t_ref, K_ref, dist_coeffs)
                face_px_ref = max(40.0, float(max(obs_ref[:, 0].ptp(), obs_ref[:, 1].ptp())))
                lm_off_norm = np.clip((obs_ref - uv_lm_ref) / face_px_ref, -0.10, 0.10)

    lk_ref_params = dict(
        winSize=(19, 19),
        maxLevel=3,
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    D_prev = D_init_sub.copy()
    uv_tracked_prev = uv_ref.copy()
    gray_prev = gray_ref
    gray_prev_f32 = gray_ref_f32
    Pcv_prev = Pcv_ref
    R_prev, K_prev = R_ref, K_ref
    vn_prev_sub = vn_ref_sub

    for si in range(n_seq - 1):
        if state.cancel_tracking:
            return True, D_out, "cancelled"

        f_next = int(frames_seq[si + 1])
        gray_next, _p2, err_n = tracker._get_frame_gray_and_pyramid(img_plane, f_next)
        if gray_next is None:
            return False, None, err_n or f"Missing frame {f_next}."
        gray_next_f32 = gray_next.astype(np.float32) if use_photometric else None
        occ_next = get_occ_mask(f_next, img_w, img_h)

        cmds.currentTime(f_next, edit=True)
        V_base_full = np.asarray(fn_mesh.getPoints(om2.MSpace.kObject), dtype=np.float64)[:, :3].copy()
        V_base_sub = V_base_full[active_ids]
        vn_full = _compute_vertex_normals(V_base_full, tri_idx)
        vn_sub = vn_full[active_ids]
        R_next, t_next = camera_utils.get_object_to_cv_cam(mesh, cam)
        K_next = tracker.get_image_plate_intrinsics(cam, img_w, img_h)
        _uv_base_next, P_cv_next = _project_points_cv(V_base_sub, scale, R_next, t_next, K_next, dist_coeffs)
        fwd_next = R_next[:, 2]
        yaw_next = float(np.degrees(np.arctan2(fwd_next[0], -fwd_next[2])))

        v_dir = -P_cv_next / np.maximum(np.linalg.norm(P_cv_next, axis=1, keepdims=True), 1e-6)
        n_cv = vn_sub @ R_next.T
        ndotv = np.sum(n_cv * v_dir, axis=1)
        vis_mask = (P_cv_next[:, 2] > 1e-3) & (ndotv > 0.05)

        # ----- Layer 1: Tight ROI Bidirectional DIS Optical Flow -----
        in_img_prev = (
            (uv_tracked_prev[:, 0] >= 0) & (uv_tracked_prev[:, 0] < img_w)
            & (uv_tracked_prev[:, 1] >= 0) & (uv_tracked_prev[:, 1] < img_h)
        )
        if np.any(in_img_prev):
            pad = 64
            x0 = max(0, int(np.floor(uv_tracked_prev[in_img_prev, 0].min())) - pad)
            y0 = max(0, int(np.floor(uv_tracked_prev[in_img_prev, 1].min())) - pad)
            x1 = min(img_w, int(np.ceil(uv_tracked_prev[in_img_prev, 0].max())) + pad)
            y1 = min(img_h, int(np.ceil(uv_tracked_prev[in_img_prev, 1].max())) + pad)
        else:
            x0, y0, x1, y1 = 0, 0, img_w, img_h

        roi_prev = np.ascontiguousarray(gray_prev[y0:y1, x0:x1])
        roi_next = np.ascontiguousarray(gray_next[y0:y1, x0:x1])
        rh, rw = roi_prev.shape[:2]

        if relax_iters == 0:
            flow_fwd = cv2.GaussianBlur(dis_flow.calc(roi_prev, roi_next, None), (3, 3), 0.6)
            flow_bwd = cv2.GaussianBlur(dis_flow.calc(roi_next, roi_prev, None), (3, 3), 0.6)
        else:
            flow_fwd = cv2.GaussianBlur(dis_flow.calc(roi_prev, roi_next, None), (5, 5), 1.3)
            flow_bwd = cv2.GaussianBlur(dis_flow.calc(roi_next, roi_prev, None), (5, 5), 1.3)

        mx = (uv_tracked_prev[:, 0] - x0).astype(np.float32).reshape(-1, 1)
        my = (uv_tracked_prev[:, 1] - y0).astype(np.float32).reshape(-1, 1)
        fx_s = cv2.remap(flow_fwd[:, :, 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
        fy_s = cv2.remap(flow_fwd[:, :, 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
        uv_f2f = uv_tracked_prev + np.column_stack([fx_s, fy_s]).astype(np.float64)

        mx2 = (uv_f2f[:, 0] - x0).astype(np.float32).reshape(-1, 1)
        my2 = (uv_f2f[:, 1] - y0).astype(np.float32).reshape(-1, 1)
        bx_s = cv2.remap(flow_bwd[:, :, 0], mx2, my2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
        by_s = cv2.remap(flow_bwd[:, :, 1], mx2, my2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
        fb_err = np.sqrt((fx_s + bx_s) ** 2 + (fy_s + by_s) ** 2).astype(np.float64)

        in_roi = (
            (uv_tracked_prev[:, 0] >= x0) & (uv_tracked_prev[:, 0] < x0 + rw)
            & (uv_tracked_prev[:, 1] >= y0) & (uv_tracked_prev[:, 1] < y0 + rh)
            & (uv_f2f[:, 0] >= 0) & (uv_f2f[:, 0] < img_w)
            & (uv_f2f[:, 1] >= 0) & (uv_f2f[:, 1] < img_h)
        )
        conf = np.exp(-0.5 * (fb_err / 1.2) ** 2)
        conf = np.where(vis_mask & in_roi, conf, 0.0)
        if occ_next is not None:
            ux = np.clip(np.round(uv_f2f[:, 0]).astype(np.int32), 0, img_w - 1)
            vy = np.clip(np.round(uv_f2f[:, 1]).astype(np.int32), 0, img_h - 1)
            conf = np.where(occ_next[vy, ux] > 0, 0.0, conf)

        uv_obs = uv_f2f.copy()

        # ----- Layer 2a: Ref-Frame Zero-Drift Anchor (LK + NCC) -----
        n_anc = 0
        if use_ref_anchor and f_next != ref_f and abs(yaw_next - yaw_ref) < 32.0:
            cand_ids = np.where(vis_mask & in_roi & (w_sub > 1e-3))[0]
            if len(cand_ids) > 0:
                p_ref_c = uv_ref[cand_ids].reshape(-1, 1, 2).astype(np.float32)
                p_init_c = uv_f2f[cand_ids].reshape(-1, 1, 2).astype(np.float32)
                p_nxt, st_f, _ = cv2.calcOpticalFlowPyrLK(gray_ref, gray_next, p_ref_c, p_init_c.copy(), **lk_ref_params)
                if p_nxt is not None and st_f is not None:
                    p_back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray_next, gray_ref, p_nxt, p_ref_c.copy(), **lk_ref_params)
                    if p_back is not None and st_b is not None:
                        p_nxt_2 = p_nxt.reshape(-1, 2).astype(np.float64)
                        fb_anc = np.linalg.norm((p_ref_c - p_back).reshape(-1, 2), axis=1)
                        ncc = _extract_patches_ncc(gray_ref, uv_ref[cand_ids], gray_next, p_nxt_2, half_win=5)
                        lk_jump = np.linalg.norm(p_nxt_2 - uv_f2f[cand_ids], axis=1)
                        good_anc = (
                            (st_f.ravel() == 1)
                            & (st_b.ravel() == 1)
                            & (fb_anc < 1.2)
                            & (ncc > 0.74)
                            & (lk_jump < 10.0 * max(1.0, img_scale))
                        )
                        if occ_next is not None and np.any(good_anc):
                            ux_a = np.clip(np.round(p_nxt_2[:, 0]).astype(np.int32), 0, img_w - 1)
                            vy_a = np.clip(np.round(p_nxt_2[:, 1]).astype(np.int32), 0, img_h - 1)
                            good_anc &= occ_next[vy_a, ux_a] == 0
                        if np.any(good_anc):
                            g_idx = cand_ids[good_anc]
                            uv_obs[g_idx] = 0.85 * p_nxt_2[good_anc] + 0.15 * uv_f2f[g_idx]
                            conf[g_idx] = np.maximum(conf[g_idx], 1.15)
                            n_anc = int(len(g_idx))

        # ----- Layer 2b: 2-Stage Coarse-to-Fine Direct Photometric IC Refinement (Mocha-Style) -----
        n_photo = 0
        if use_photometric and tpl_ref_coarse is not None and tpl_ref_fine is not None and gray_next_f32 is not None:
            J_next_ic = _compute_proj_jac_local(P_cv_next, scale, R_next, K_next, dist_coeffs)
            ic_vis = vis_mask & (w_sub > 1e-3)
            ic_scale = max(1.0, img_scale)

            # Stage 1: Coarse 11x11 (locks smooth skin & recovers larger per-frame motion)
            uv_c1, c1, _n_c1 = _refine_photometric_ic(
                gray_next_f32=gray_next_f32,
                uv_init=uv_obs,
                J_next=J_next_ic,
                e1=e1_ref,
                e2=e2_ref,
                tpl=tpl_ref_coarse,
                vis_mask=ic_vis,
                occ_next=occ_next,
                iters=4,
                max_step_px=4.5 * ic_scale,
                min_zncc=0.74,
                max_total_px=5.5 * ic_scale,
            )
            h1 = c1 > 0.0
            if np.any(h1):
                uv_obs[h1] = uv_c1[h1]

            # Stage 2: Fine 7x7 (sub-pixel lock on pores, edges, eyebrows & lips)
            uv_c2, c2, _n_c2 = _refine_photometric_ic(
                gray_next_f32=gray_next_f32,
                uv_init=uv_obs,
                J_next=J_next_ic,
                e1=e1_ref,
                e2=e2_ref,
                tpl=tpl_ref_fine,
                vis_mask=ic_vis,
                occ_next=occ_next,
                iters=3,
                max_step_px=2.0 * ic_scale,
                min_zncc=0.76,
                max_total_px=2.5 * ic_scale,
            )
            h2 = c2 > 0.0
            if np.any(h2):
                uv_obs[h2] = uv_c2[h2]

            ph_ref_hit = h1 | h2
            ph_score = np.maximum(c1, c2)
            if np.any(ph_ref_hit):
                conf[ph_ref_hit] = np.maximum(conf[ph_ref_hit], 1.50 + 0.90 * ph_score[ph_ref_hit])
                n_photo = int(np.sum(ph_ref_hit))

            # Fast prev -> next 11x11 IC polish for newly exposed / large-angle verts not locked by ref
            miss_ids = np.where(vis_mask & (~ph_ref_hit) & in_roi & (w_sub > 1e-3))[0]
            if len(miss_ids) > 0:
                J_pm = _compute_proj_jac_local(Pcv_prev[miss_ids], scale, R_prev, K_prev, dist_coeffs)
                e1_m, e2_m = _build_local_tangent_frames(vn_prev_sub[miss_ids])
                tpl_pm = _build_photometric_templates(
                    gray_prev_f32,
                    uv_tracked_prev[miss_ids],
                    J_pm,
                    e1_m,
                    e2_m,
                    np.ones(len(miss_ids), dtype=bool),
                    half_win=5,
                    min_std=1.8,
                )
                uv_p2n, p2n_conf, n_p2n = _refine_photometric_ic(
                    gray_next_f32=gray_next_f32,
                    uv_init=uv_obs[miss_ids],
                    J_next=J_next_ic[miss_ids],
                    e1=e1_m,
                    e2=e2_m,
                    tpl=tpl_pm,
                    vis_mask=np.ones(len(miss_ids), dtype=bool),
                    occ_next=occ_next,
                    iters=3,
                    max_step_px=3.0 * ic_scale,
                    min_zncc=0.80,
                    max_total_px=3.5 * ic_scale,
                )
                p2n_hit = p2n_conf > 0.0
                if np.any(p2n_hit):
                    g_m = miss_ids[p2n_hit]
                    uv_obs[g_m] = 0.85 * uv_p2n[p2n_hit] + 0.15 * uv_obs[g_m]
                    conf[g_m] = np.maximum(conf[g_m], 1.00 + 0.40 * p2n_conf[p2n_hit])
                    n_photo += n_p2n

        # Pre-solve spatial neighbor outlier filter (suppresses isolated pops before Gauss-Newton)
        uv_obs, conf, _n_pop = _filter_spatial_flow_outliers(
            uv_obs, uv_f2f, uv_tracked_prev, conf, w_sub, A_sub, max(1.0, img_scale)
        )

        # ----- Layer 3: MediaPipe 478 Exact Landmark Lock -----
        lm_obs_uv = None
        lm_wt_step = None
        if lm_info is not None:
            p_nxt_img = tracker.resolve_image_path_for_frame(img_plane, f_next)
            bgr_next = cv2.imread(p_nxt_img, cv2.IMREAD_COLOR) if p_nxt_img else None
            if bgr_next is not None:
                target_be = str(lm_info.get("backend", "MP478"))
                det_next = face_reshape.detect_dense_landmarks_with_crop(bgr_next, preferred_backend=target_be)
                if det_next is not None and det_next[4] == target_be:
                    bh_n, bw_n = bgr_next.shape[:2]
                    sc_xy_n = np.array([float(img_w) / float(max(1, bw_n)), float(img_h) / float(max(1, bh_n))], dtype=np.float64)
                    obs_raw = det_next[1][lm_info["mp_indices"]] * sc_xy_n
                    if lm_off_norm is not None:
                        face_px_n = max(40.0, float(max(obs_raw[:, 0].ptp(), obs_raw[:, 1].ptp())))
                        yaw_diff = abs(yaw_next - yaw_ref)
                        yaw_fade = max(0.0, 1.0 - max(0.0, yaw_diff - 12.0) / 25.0)
                        lm_obs_uv = obs_raw - (lm_off_norm * face_px_n * yaw_fade)
                    else:
                        lm_obs_uv = obs_raw
                    tv_l = lm_info["tv"]
                    P_lm_base = (
                        lm_info["tb"][:, 0:1] * V_base_full[tv_l[:, 0]]
                        + lm_info["tb"][:, 1:2] * V_base_full[tv_l[:, 1]]
                        + lm_info["tb"][:, 2:3] * V_base_full[tv_l[:, 2]]
                    ) * scale
                    P_lm_cv = (P_lm_base @ R_next.T) + t_next.reshape(1, 3)
                    n_lm_loc = (
                        lm_info["tb"][:, 0:1] * vn_full[tv_l[:, 0]]
                        + lm_info["tb"][:, 1:2] * vn_full[tv_l[:, 1]]
                        + lm_info["tb"][:, 2:3] * vn_full[tv_l[:, 2]]
                    )
                    n_lm_loc /= np.maximum(np.linalg.norm(n_lm_loc, axis=1, keepdims=True), 1e-8)
                    v_lm = -P_lm_cv / np.maximum(np.linalg.norm(P_lm_cv, axis=1, keepdims=True), 1e-6)
                    ndotv_lm = np.sum((n_lm_loc @ R_next.T) * v_lm, axis=1)
                    vis_lm = np.clip((ndotv_lm - 0.10) / 0.25, 0.0, 1.0)
                    vis_lm = np.where(P_lm_cv[:, 2] > 1e-3, vis_lm, 0.0)
                    if occ_next is not None:
                        ux_l = np.clip(np.round(lm_obs_uv[:, 0]).astype(np.int32), 0, img_w - 1)
                        vy_l = np.clip(np.round(lm_obs_uv[:, 1]).astype(np.int32), 0, img_h - 1)
                        vis_lm = np.where(occ_next[vy_l, ux_l] > 0, 0.0, vis_lm)
                    lm_wt_step = lm_info["lm_w"] * vis_lm
                    if target_be == "GLR729" and det_next[2] is not None:
                        in_b_glr = (
                            (lm_obs_uv[:, 0] >= 2.0) & (lm_obs_uv[:, 0] <= float(img_w) - 2.0)
                            & (lm_obs_uv[:, 1] >= 2.0) & (lm_obs_uv[:, 1] <= float(img_h) - 2.0)
                        )
                        sig_n = np.asarray(det_next[2], dtype=np.float64)[lm_info["mp_indices"]] * float(max(sc_xy_n[0], sc_xy_n[1]))
                        lm_wt_step = np.where(in_b_glr, lm_wt_step / (1.0 + (sig_n / 6.0) ** 2), 0.0)

        # ----- Layer 4: Sparse SPD Gauss-Newton + Anti-Fold Relax -----
        D_sol = _solve_sparse_warp_step(
            V_base_sub=V_base_sub,
            vn_sub=vn_sub,
            w_sub=w_sub,
            scale=scale,
            R_next=R_next,
            t_next=t_next,
            K_next=K_next,
            dist_coeffs=dist_coeffs,
            D_prev_sub=D_prev,
            obs_uv=uv_obs,
            obs_conf=conf,
            max_disp_px=max_disp_px,
            lm_sub_tv=lm_info["sub_tv"] if lm_info is not None else None,
            lm_tb=lm_info["tb"] if lm_info is not None else None,
            lm_obs_uv=lm_obs_uv,
            lm_wt=lm_wt_step,
            LtL_sub=LtL_sub,
            lam_lap=lam_lap,
            lam_nrm=lam_nrm,
            lam_temp=lam_temp,
            lam_rest=lam_rest,
            uv_prev_sub=uv_tracked_prev,
            img_scale=img_scale,
            gn_iters=3,
        )

        D_full = np.zeros((n_verts, 3), dtype=np.float64)
        D_full[active_ids] = D_sol
        n_base = np.cross(
            V_base_full[tri_idx[:, 1]] - V_base_full[tri_idx[:, 0]],
            V_base_full[tri_idx[:, 2]] - V_base_full[tri_idx[:, 0]],
        )
        area_base = 0.5 * np.linalg.norm(n_base, axis=1)
        n_base_u = n_base / np.maximum(np.linalg.norm(n_base, axis=1, keepdims=True), 1e-12)
        D_full = _spatial_relax_displacements(
            V_base_full=V_base_full,
            D_full=D_full,
            A_norm=A_norm_full,
            A_adj=A_full,
            tri_idx=tri_idx,
            area_ref=area_base,
            n_ref_u=n_base_u,
            pin_mask=pin_full_mask,
            relax_iters=relax_iters,
            alpha=0.28,
            edge_len_ref=edge_len_full,
        )
        D_sol = D_full[active_ids]
        D_out[si + 1] = D_sol

        uv_next_sol, Pcv_next_sol = _project_points_cv(V_base_sub + D_sol, scale, R_next, t_next, K_next, dist_coeffs)
        D_prev = D_sol
        uv_tracked_prev = uv_next_sol
        gray_prev = gray_next
        gray_prev_f32 = gray_next_f32
        Pcv_prev = Pcv_next_sol
        R_prev, K_prev = R_next, K_next
        vn_prev_sub = vn_sub

        if progress_cb:
            ph_tag = f"+PH({n_photo})" if use_photometric else ""
            lm_tag = "+MP478" if lm_obs_uv is not None else ""
            progress_cb(f_next, f"MeshWarp [DIS+ANC({n_anc}){ph_tag}{lm_tag}] F{f_next}")

    return True, D_out, ""


# ---------------------------------------------------------------------------
# Public API: Single-Range Track & Bidirectional Keyframe Refine
# ---------------------------------------------------------------------------

def _prepare_warp_context(mesh: str, extra_active_verts: Optional[List[int]] = None, use_face_landmarks: bool = True):
    from maya_geotracker import face_reshape

    state = state_mod.GeoTrackerState.instance()
    V_init, tri_idx, tri_face_ids = _get_mesh_verts_and_tris(mesh)
    n_verts = len(V_init)
    if not state.mesh_warp_weights:
        if face_reshape.is_reshapable_mesh(mesh):
            ok_w, msg_w, _cnt = build_auto_face_skin_weights(mesh)
            if not ok_w:
                return None, msg_w
        else:
            ok_w, msg_w, _cnt = set_all_unmasked_weights(mesh)
            if not ok_w:
                return None, msg_w

    w_full = _weights_dict_to_array(state.mesh_warp_weights, n_verts)
    if extra_active_verts:
        for vid in extra_active_verts:
            if 0 <= int(vid) < n_verts and w_full[int(vid)] < 0.5:
                w_full[int(vid)] = 1.0

    if not np.any(w_full > 1e-4):
        return None, "Warp region is empty. Paint or set a region first."

    A_full = _build_mesh_adjacency(n_verts, tri_idx)
    A_norm_full = _build_row_norm_adjacency(n_verts, tri_idx)
    pin_full_mask = w_full <= 1e-4
    core_mask = w_full > 1e-3
    boundary_mask = ((A_full @ core_mask.astype(np.float64)) > 0.0) & (~core_mask)
    active_mask = core_mask | boundary_mask
    active_ids = np.where(active_mask)[0].astype(np.int32)
    m_sub = len(active_ids)
    w_sub = w_full[active_ids].copy()
    w_sub[boundary_mask[active_ids]] = 0.0

    active_map = np.full(n_verts, -1, dtype=np.int32)
    active_map[active_ids] = np.arange(m_sub, dtype=np.int32)

    L_full = _build_mesh_laplacian(n_verts, tri_idx)
    LtL_sub = L_full[active_ids][:, active_ids].tocsr()
    A_sub = A_full[active_ids][:, active_ids].tocsr()
    edge_len_full = _compute_vertex_rest_edge_lengths(V_init, tri_idx)

    lm_info = (
        _build_ict_warp_landmarks(mesh, tri_idx, tri_face_ids, n_verts, active_map, excluded_faces=None)
        if use_face_landmarks else None
    )
    return {
        "n_verts": n_verts,
        "tri_idx": tri_idx,
        "A_full": A_full,
        "A_sub": A_sub,
        "A_norm_full": A_norm_full,
        "edge_len_full": edge_len_full,
        "pin_full_mask": pin_full_mask,
        "active_ids": active_ids,
        "active_map": active_map,
        "w_sub": w_sub,
        "LtL_sub": LtL_sub,
        "lm_info": lm_info,
    }, ""


def track_mesh_warp_range(
    start_frame: int,
    end_frame: int,
    ref_frame: Optional[int] = None,
    stiffness: str = "absolute_lock",
    use_ref_anchor: bool = True,
    use_photometric: bool = True,
    use_face_landmarks: bool = True,
    bake_mode: str = "adaptive_svd",
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[bool, str]:
    """Run Mocha-grade non-rigid Surface Mesh Warp tracking across `start_frame..end_frame`."""
    state = state_mod.GeoTrackerState.instance()
    mesh = state.mesh_transform
    cam = state.camera_transform

    if not mesh or not cmds.objExists(mesh) or not cam or not cmds.objExists(cam):
        return False, "Select a valid Target Mesh and Camera first."
    img_plane = tracker.get_camera_image_plane(cam)
    if not img_plane:
        return False, f"No Image Plane found on camera '{cam}'."

    f0, f1 = min(int(start_frame), int(end_frame)), max(int(start_frame), int(end_frame))
    if f1 <= f0:
        return False, "Need at least 2 frames to track Surface Mesh Warp."
    frames = list(range(f0, f1 + 1))
    n_frames = len(frames)

    ref_f = int(getattr(state, "mesh_warp_ref_frame", f0)) if ref_frame is None else int(ref_frame)
    if ref_f < f0 or ref_f > f1:
        ref_f = f0
    ref_idx = frames.index(ref_f)

    ctx, err_ctx = _prepare_warp_context(mesh, use_face_landmarks=use_face_landmarks)
    if ctx is None:
        return False, err_ctx

    active_ids = ctx["active_ids"]
    m_sub = len(active_ids)
    stiffness_params = STIFFNESS_PRESETS.get(stiffness, STIFFNESS_PRESETS["absolute_lock"])
    bake_smooth_win = int(stiffness_params[6]) if len(stiffness_params) > 6 else 0
    dist_coeffs = camera_utils.get_dist_coeffs(state.lens_k1, state.lens_k2)
    scale = camera_utils.get_mesh_scale(mesh)

    def _get_occ_mask(f_num: int, img_w: int, img_h: int) -> Optional[np.ndarray]:
        if not state.mask_2d_path:
            return None
        return tracker.load_2d_occlusion_mask(
            state.mask_2d_path, f_num, img_w, img_h,
            invert=state.mask_2d_invert, strict_sequence=state.mask_2d_sequence_mode,
        )

    saved_plugs = _temporarily_disable_warp(mesh)
    dis_flow = _create_dis_flow()
    D_frames = np.zeros((n_frames, m_sub, 3), dtype=np.float64)

    state.tracking_active = True
    state.cancel_tracking = False
    state.notify()

    total_steps = n_frames - 1
    done = [0]

    def _on_step(_f_num: int, msg: str):
        done[0] += 1
        state.last_status = f"{msg} ({done[0]}/{total_steps})"
        if progress_cb:
            progress_cb(done[0], total_steps, state.last_status)

    try:
        with tracker._suspend_viewport_refresh():
            mesh_dag = camera_utils.get_mesh_shape_dag(mesh)
            fn_mesh = om2.MFnMesh(mesh_dag)
            sweeps = []
            if ref_idx < n_frames - 1:
                sweeps.append(list(range(ref_idx, n_frames)))
            if ref_idx > 0:
                sweeps.append(list(range(ref_idx, -1, -1)))

            D_zero = np.zeros((m_sub, 3), dtype=np.float64)
            for sw in sweeps:
                seq_frames = [frames[i] for i in sw]
                ok_s, D_sw, err_s = _track_warp_segment(
                    mesh=mesh, cam=cam, img_plane=img_plane, fn_mesh=fn_mesh,
                    frames_seq=seq_frames, D_init_sub=D_zero,
                    active_ids=active_ids, w_sub=ctx["w_sub"], pin_full_mask=ctx["pin_full_mask"],
                    tri_idx=ctx["tri_idx"], A_full=ctx["A_full"], A_norm_full=ctx["A_norm_full"],
                    LtL_sub=ctx["LtL_sub"], lm_info=ctx["lm_info"],
                    scale=scale, dist_coeffs=dist_coeffs, stiffness_params=stiffness_params,
                    use_ref_anchor=use_ref_anchor, use_photometric=use_photometric,
                    get_occ_mask=_get_occ_mask, dis_flow=dis_flow, progress_cb=_on_step,
                    A_sub=ctx["A_sub"], edge_len_full=ctx["edge_len_full"],
                )
                if not ok_s:
                    return False, err_s
                if state.cancel_tracking:
                    return True, f"Surface Mesh Warp cancelled ({done[0]}/{total_steps} frames solved)."
                for si, fi in enumerate(sw):
                    D_frames[fi] = D_sw[si]

        _restore_warp_plugs(saved_plugs)
        saved_plugs = []
        ok_b, msg_b, _node, _r_cnt, _max_err = bake_warp_result(
            mesh_transform=mesh, frames=frames, D_frames=D_frames, active_ids=active_ids,
            ref_frame=ref_f, pinned_frames=[ref_f], smooth_window=bake_smooth_win, bake_mode=bake_mode,
        )
        if not ok_b:
            return False, msg_b
        state.last_status = msg_b
        return True, msg_b
    finally:
        _restore_warp_plugs(saved_plugs)
        state.tracking_active = False
        state.cancel_tracking = False
        state.notify()
        try:
            omui2.M3dView.active3dView().refresh(False, True)
        except Exception:
            pass


def _extract_existing_warp_frames(
    mesh_transform: str,
    bs_node: str,
    frames: List[int],
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int]]]:
    """Reconstruct `(T, N, 3)` baked warp deltas (excluding temp `warpKey_*`) & keyframe span."""
    if not bs_node or not cmds.objExists(bs_node):
        return None, None
    all_tgts = face_tracker.get_blendshape_targets(bs_node)
    mode_tgts = [t for t in all_tgts if not t.startswith("warpKey_")]
    if not mode_tgts:
        return None, None

    k_times = cmds.keyframe(bs_node, attribute=mode_tgts[0], query=True, timeChange=True) or []
    if not k_times:
        return None, None
    span = (int(round(min(k_times))), int(round(max(k_times))))

    try:
        _V0, deltas, _mask = face_tracker.extract_blendshape_deltas(mesh_transform, bs_node, mode_tgts)
    except Exception:
        return None, None

    n_t = len(frames)
    n_k = len(mode_tgts)
    W = np.zeros((n_t, n_k), dtype=np.float64)
    for k_i, t_name in enumerate(mode_tgts):
        plug = f"{bs_node}.{t_name}"
        if not cmds.objExists(plug):
            continue
        for f_i, f_num in enumerate(frames):
            W[f_i, k_i] = float(cmds.getAttr(plug, time=int(f_num)))

    D_existing = np.einsum("tk,kvc->tvc", W, deltas)
    return D_existing, span


def refine_warp_between_keyframes(
    stiffness: str = "absolute_lock",
    use_ref_anchor: bool = True,
    use_photometric: bool = True,
    use_face_landmarks: bool = True,
    bake_mode: str = "adaptive_svd",
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
) -> Tuple[bool, str]:
    """Non-destructive Mocha AdjustTrack corrective refine (with full-range fallback tracking)."""
    state = state_mod.GeoTrackerState.instance()
    mesh = state.mesh_transform
    cam = state.camera_transform

    if not mesh or not cmds.objExists(mesh) or not cam or not cmds.objExists(cam):
        return False, "Select a valid Target Mesh and Camera first."
    img_plane = tracker.get_camera_image_plane(cam)
    if not img_plane:
        return False, f"No Image Plane found on camera '{cam}'."

    raw_keys: Dict[int, Dict[int, List[float]]] = {
        int(f): dict(vmap) for f, vmap in (getattr(state, "mesh_warp_keyframes", {}) or {}).items()
    }
    if not raw_keys:
        return False, "Mark at least 1 Warp Keyframe first."

    keys = sorted(raw_keys.keys())
    old_bs = find_warp_blendshape(mesh)
    bs_span: Optional[Tuple[int, int]] = None
    if old_bs and cmds.objExists(old_bs):
        all_tgts = face_tracker.get_blendshape_targets(old_bs)
        mode_tgts = [t for t in all_tgts if not t.startswith("warpKey_")]
        if mode_tgts:
            kt = cmds.keyframe(old_bs, attribute=mode_tgts[0], query=True, timeChange=True) or []
            if kt:
                bs_span = (int(round(min(kt))), int(round(max(kt))))

    if start_frame is None:
        tl_min = int(round(cmds.playbackOptions(query=True, minTime=True)))
    else:
        tl_min = int(start_frame)
    if end_frame is None:
        tl_max = int(round(cmds.playbackOptions(query=True, maxTime=True)))
    else:
        tl_max = int(end_frame)

    f_start = min(keys[0], bs_span[0] if bs_span is not None else keys[0], tl_min)
    f_end = max(keys[-1], bs_span[1] if bs_span is not None else keys[-1], tl_max)
    frames = list(range(f_start, f_end + 1))
    n_frames = len(frames)

    # ------------------------------------------------------------------
    # Path 1: Non-Destructive Mocha-Style Corrective AdjustTrack
    # ------------------------------------------------------------------
    if old_bs and bs_span is not None and bs_span[1] > bs_span[0] and bs_span[0] <= f_start and bs_span[1] >= f_end:
        if progress_cb:
            progress_cb(0, 2, f"Extracting existing warp track F{f_start}..F{f_end}...")
        D_base_full, _sp = _extract_existing_warp_frames(mesh, old_bs, frames)
        if D_base_full is not None:
            base_mags = np.max(np.linalg.norm(D_base_full, axis=2), axis=0)
            extra_verts: List[int] = [int(i) for i in np.where(base_mags > 1e-4)[0]]
            for vmap in raw_keys.values():
                extra_verts.extend(int(v) for v in vmap.keys())

            ctx, err_ctx = _prepare_warp_context(mesh, extra_active_verts=extra_verts, use_face_landmarks=False)
            if ctx is None:
                return False, err_ctx

            active_ids = ctx["active_ids"]
            active_map = ctx["active_map"]
            m_sub = len(active_ids)

            def _key_delta_sub_p1(f_key: int) -> np.ndarray:
                D_k = np.zeros((m_sub, 3), dtype=np.float64)
                for vid, d in raw_keys.get(int(f_key), {}).items():
                    vi = int(vid)
                    if 0 <= vi < ctx["n_verts"]:
                        si = int(active_map[vi])
                        if si >= 0:
                            D_k[si] = d
                return D_k

            D_base_sub = D_base_full[:, active_ids, :]
            C_key: Dict[int, np.ndarray] = {
                int(k): (_key_delta_sub_p1(k) - D_base_sub[int(k) - f_start])
                for k in keys
            }

            C_frames = np.zeros((n_frames, m_sub, 3), dtype=np.float64)
            for k in keys:
                C_frames[int(k) - f_start] = C_key[int(k)]

            # Between consecutive Warp Keys: C1 Cubic Hermite corrective blend
            for k_i in range(len(keys) - 1):
                ka = int(keys[k_i])
                kb = int(keys[k_i + 1])
                span_k = float(max(1, kb - ka))
                C_a = C_key[ka]
                C_b = C_key[kb]
                for f_num in range(ka + 1, kb):
                    u = float(f_num - ka) / span_k
                    w_h = 3.0 * u * u - 2.0 * u * u * u
                    C_frames[f_num - f_start] = (1.0 - w_h) * C_a + w_h * C_b

            # Smooth C1 falloff before first key (leaves earlier frames 100% untouched)
            k0 = int(keys[0])
            if k0 > f_start:
                fade_pre = min(12, k0 - f_start)
                pre_start = k0 - fade_pre
                C_0 = C_key[k0]
                for f_num in range(pre_start, k0):
                    u = float(f_num - pre_start) / float(max(1, fade_pre))
                    w_h = 3.0 * u * u - 2.0 * u * u * u
                    C_frames[f_num - f_start] = w_h * C_0

            # Smooth C1 falloff after last key (leaves later frames 100% untouched)
            kl = int(keys[-1])
            if kl < f_end:
                fade_post = min(12, f_end - kl)
                C_l = C_key[kl]
                for f_num in range(kl + 1, kl + fade_post + 1):
                    u = float(f_num - kl) / float(max(1, fade_post))
                    w_h = 3.0 * u * u - 2.0 * u * u * u
                    C_frames[f_num - f_start] = (1.0 - w_h) * C_l

            D_frames = D_base_sub + C_frames
            ref_f = int(getattr(state, "mesh_warp_ref_frame", f_start))
            if ref_f < f_start or ref_f > f_end:
                ref_f = f_start
            pin_frames = list(keys)
            if ref_f not in pin_frames and float(np.max(np.abs(D_frames[ref_f - f_start]))) < 1e-6:
                pin_frames.append(ref_f)

            if progress_cb:
                progress_cb(1, 2, f"Baking AdjustTrack corrective warp F{f_start}..F{f_end}...")

            ok_bk, msg_bk, _node, _cnt, _err = bake_warp_result(
                mesh_transform=mesh,
                frames=frames,
                D_frames=D_frames,
                active_ids=active_ids,
                ref_frame=ref_f,
                pinned_frames=pin_frames,
                smooth_window=0,
                bake_mode=bake_mode,
            )
            if not ok_bk:
                return False, msg_bk
            msg = (
                f"AdjustTrack Refined {len(keys)} Warp Key(s) across F{f_start}..F{f_end} "
                f"(non-destructive) — {msg_bk}"
            )
            state.last_status = msg
            state.notify()
            return True, msg

    # ------------------------------------------------------------------
    # Path 2: Fallback Full-Range Bidirectional Optical-Flow Refine
    # ------------------------------------------------------------------
    if len(raw_keys) == 1:
        rf = int(getattr(state, "mesh_warp_ref_frame", f_start))
        if rf not in raw_keys:
            raw_keys[rf] = {}
        else:
            return False, "Mark at least 2 distinct Warp Keyframes to run Bidirectional Refine."

    keys = sorted(raw_keys.keys())
    f_start = min(f_start, keys[0])
    f_end = max(f_end, keys[-1])
    frames = list(range(f_start, f_end + 1))
    n_frames = len(frames)

    extra_verts_p2: List[int] = []
    for vmap in raw_keys.values():
        extra_verts_p2.extend(int(v) for v in vmap.keys())

    ctx, err_ctx = _prepare_warp_context(mesh, extra_active_verts=extra_verts_p2, use_face_landmarks=use_face_landmarks)
    if ctx is None:
        return False, err_ctx

    active_ids = ctx["active_ids"]
    active_map = ctx["active_map"]
    m_sub = len(active_ids)

    def _key_delta_sub(f_key: int) -> np.ndarray:
        D_k = np.zeros((m_sub, 3), dtype=np.float64)
        for vid, d in raw_keys.get(int(f_key), {}).items():
            vi = int(vid)
            if 0 <= vi < ctx["n_verts"]:
                si = int(active_map[vi])
                if si >= 0:
                    D_k[si] = d
        return D_k

    stiffness_params = STIFFNESS_PRESETS.get(stiffness, STIFFNESS_PRESETS["absolute_lock"])
    bake_smooth_win = int(stiffness_params[6]) if len(stiffness_params) > 6 else 0
    dist_coeffs = camera_utils.get_dist_coeffs(state.lens_k1, state.lens_k2)
    scale = camera_utils.get_mesh_scale(mesh)

    def _get_occ_mask(f_num: int, img_w: int, img_h: int) -> Optional[np.ndarray]:
        if not state.mask_2d_path:
            return None
        return tracker.load_2d_occlusion_mask(
            state.mask_2d_path, f_num, img_w, img_h,
            invert=state.mask_2d_invert, strict_sequence=state.mask_2d_sequence_mode,
        )

    saved_plugs = _temporarily_disable_warp(mesh)
    dis_flow = _create_dis_flow()
    D_frames = np.zeros((n_frames, m_sub, 3), dtype=np.float64)

    state.tracking_active = True
    state.cancel_tracking = False
    state.notify()

    total_steps = 2 * (keys[-1] - keys[0]) + (keys[0] - f_start) + (f_end - keys[-1])
    done = [0]

    def _on_step(_f_num: int, msg: str):
        done[0] += 1
        state.last_status = f"[Refine] {msg} ({done[0]}/{max(1, total_steps)})"
        if progress_cb:
            progress_cb(done[0], max(1, total_steps), state.last_status)

    try:
        with tracker._suspend_viewport_refresh():
            mesh_dag = camera_utils.get_mesh_shape_dag(mesh)
            fn_mesh = om2.MFnMesh(mesh_dag)

            # Outward pre-key backward track so F_start..keys[0] is never frozen
            if f_start < keys[0]:
                seq_pre = list(range(keys[0], f_start - 1, -1))
                D_k0 = _key_delta_sub(keys[0])
                ok_p, D_pre, err_p = _track_warp_segment(
                    mesh=mesh, cam=cam, img_plane=img_plane, fn_mesh=fn_mesh,
                    frames_seq=seq_pre, D_init_sub=D_k0,
                    active_ids=active_ids, w_sub=ctx["w_sub"], pin_full_mask=ctx["pin_full_mask"],
                    tri_idx=ctx["tri_idx"], A_full=ctx["A_full"], A_norm_full=ctx["A_norm_full"],
                    LtL_sub=ctx["LtL_sub"], lm_info=ctx["lm_info"],
                    scale=scale, dist_coeffs=dist_coeffs, stiffness_params=stiffness_params,
                    use_ref_anchor=use_ref_anchor, use_photometric=use_photometric,
                    get_occ_mask=_get_occ_mask, dis_flow=dis_flow, progress_cb=_on_step,
                    A_sub=ctx["A_sub"], edge_len_full=ctx["edge_len_full"],
                )
                if not ok_p:
                    return False, err_p
                if state.cancel_tracking:
                    return True, "Bidirectional Warp Refine cancelled."
                for li, f_num in enumerate(seq_pre):
                    D_frames[f_num - f_start] = D_pre[li]

            for k_i in range(len(keys) - 1):
                ka = keys[k_i]
                kb = keys[k_i + 1]
                seq_fwd = list(range(ka, kb + 1))
                seq_bwd = list(range(kb, ka - 1, -1))
                D_ka = _key_delta_sub(ka)
                D_kb = _key_delta_sub(kb)

                ok_f, D_fwd, err_f = _track_warp_segment(
                    mesh=mesh, cam=cam, img_plane=img_plane, fn_mesh=fn_mesh,
                    frames_seq=seq_fwd, D_init_sub=D_ka,
                    active_ids=active_ids, w_sub=ctx["w_sub"], pin_full_mask=ctx["pin_full_mask"],
                    tri_idx=ctx["tri_idx"], A_full=ctx["A_full"], A_norm_full=ctx["A_norm_full"],
                    LtL_sub=ctx["LtL_sub"], lm_info=ctx["lm_info"],
                    scale=scale, dist_coeffs=dist_coeffs, stiffness_params=stiffness_params,
                    use_ref_anchor=use_ref_anchor, use_photometric=use_photometric,
                    get_occ_mask=_get_occ_mask, dis_flow=dis_flow, progress_cb=_on_step,
                    A_sub=ctx["A_sub"], edge_len_full=ctx["edge_len_full"],
                )
                if not ok_f:
                    return False, err_f
                if state.cancel_tracking:
                    return True, "Bidirectional Warp Refine cancelled."

                ok_b, D_bwd_rev, err_b = _track_warp_segment(
                    mesh=mesh, cam=cam, img_plane=img_plane, fn_mesh=fn_mesh,
                    frames_seq=seq_bwd, D_init_sub=D_kb,
                    active_ids=active_ids, w_sub=ctx["w_sub"], pin_full_mask=ctx["pin_full_mask"],
                    tri_idx=ctx["tri_idx"], A_full=ctx["A_full"], A_norm_full=ctx["A_norm_full"],
                    LtL_sub=ctx["LtL_sub"], lm_info=ctx["lm_info"],
                    scale=scale, dist_coeffs=dist_coeffs, stiffness_params=stiffness_params,
                    use_ref_anchor=use_ref_anchor, use_photometric=use_photometric,
                    get_occ_mask=_get_occ_mask, dis_flow=dis_flow, progress_cb=_on_step,
                    A_sub=ctx["A_sub"], edge_len_full=ctx["edge_len_full"],
                )
                if not ok_b:
                    return False, err_b
                if state.cancel_tracking:
                    return True, "Bidirectional Warp Refine cancelled."

                D_bwd = D_bwd_rev[::-1]
                span = float(max(1, kb - ka))
                for li, f_num in enumerate(seq_fwd):
                    fi = f_num - f_start
                    if li == 0:
                        D_frames[fi] = D_ka
                    elif li == len(seq_fwd) - 1:
                        D_frames[fi] = D_kb
                    else:
                        u = float(li) / span
                        w_h = 3.0 * u * u - 2.0 * u * u * u  # C1 Cubic Hermite
                        D_blend = (1.0 - w_h) * D_fwd[li] + w_h * D_bwd[li]
                        # Final Anti-Fold safety pass on interior blended frame
                        D_full = np.zeros((ctx["n_verts"], 3), dtype=np.float64)
                        D_full[active_ids] = D_blend
                        cmds.currentTime(f_num, edit=True)
                        V_bf = np.asarray(fn_mesh.getPoints(om2.MSpace.kObject), dtype=np.float64)[:, :3]
                        t_idx = ctx["tri_idx"]
                        nb = np.cross(V_bf[t_idx[:, 1]] - V_bf[t_idx[:, 0]], V_bf[t_idx[:, 2]] - V_bf[t_idx[:, 0]])
                        ab = 0.5 * np.linalg.norm(nb, axis=1)
                        nb_u = nb / np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-12)
                        D_full = _spatial_relax_displacements(
                            V_bf, D_full, ctx["A_norm_full"], ctx["A_full"], t_idx, ab, nb_u,
                            ctx["pin_full_mask"], relax_iters=0, alpha=0.35,
                            edge_len_ref=ctx["edge_len_full"],
                        )
                        D_frames[fi] = D_full[active_ids]

            # Outward post-key forward track so keys[-1]..F_end is never frozen
            if f_end > keys[-1]:
                seq_post = list(range(keys[-1], f_end + 1))
                D_kl = _key_delta_sub(keys[-1])
                ok_po, D_post, err_po = _track_warp_segment(
                    mesh=mesh, cam=cam, img_plane=img_plane, fn_mesh=fn_mesh,
                    frames_seq=seq_post, D_init_sub=D_kl,
                    active_ids=active_ids, w_sub=ctx["w_sub"], pin_full_mask=ctx["pin_full_mask"],
                    tri_idx=ctx["tri_idx"], A_full=ctx["A_full"], A_norm_full=ctx["A_norm_full"],
                    LtL_sub=ctx["LtL_sub"], lm_info=ctx["lm_info"],
                    scale=scale, dist_coeffs=dist_coeffs, stiffness_params=stiffness_params,
                    use_ref_anchor=use_ref_anchor, use_photometric=use_photometric,
                    get_occ_mask=_get_occ_mask, dis_flow=dis_flow, progress_cb=_on_step,
                    A_sub=ctx["A_sub"], edge_len_full=ctx["edge_len_full"],
                )
                if not ok_po:
                    return False, err_po
                if state.cancel_tracking:
                    return True, "Bidirectional Warp Refine cancelled."
                for li, f_num in enumerate(seq_post):
                    D_frames[f_num - f_start] = D_post[li]

        _restore_warp_plugs(saved_plugs)
        saved_plugs = []
        ref_f = keys[0]
        ok_bk, msg_bk, _node, _cnt, _err = bake_warp_result(
            mesh_transform=mesh, frames=frames, D_frames=D_frames, active_ids=active_ids,
            ref_frame=ref_f, pinned_frames=keys, smooth_window=bake_smooth_win, bake_mode=bake_mode,
        )
        if not ok_bk:
            return False, msg_bk
        msg = f"Refined {len(keys)} Warp Keys ({', '.join(f'F{k}' for k in keys)}) across F{f_start}..F{f_end} — {msg_bk}"
        state.last_status = msg
        return True, msg
    finally:
        _restore_warp_plugs(saved_plugs)
        state.tracking_active = False
        state.cancel_tracking = False
        state.notify()
        try:
            omui2.M3dView.active3dView().refresh(False, True)
        except Exception:
            pass
