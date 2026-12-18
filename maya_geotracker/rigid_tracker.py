"""Open-Source 3D Rigid Object Tracking Suite for Maya GeoTracker v0.9.5.

Provides three complementary tracking engines running natively inside Maya's
`onnxruntime` + OpenCV + SciPy stack (no external processes or PyTorch/CUDA):
  1. `hybrid_xfeat` — XFeat ONNX neural feature matching + Bidirectional LK flow
     + Keyframe Anchor Bank (anti-drift, fast motion & motion-blur resilient).
  2. `silhouette`   — SRT3D-style 3D RGB Foreground/Background Region Model +
     directional contour 1D correspondence search (specializes in textureless/glossy
     rigid objects, and snaps directly to Tab 2 `Smart Select AI` masks when active).
  3. `hybrid_full`  — Joint Soft-L1 6-DoF optimization fusing XFeat + LK +
     Keyframe Anchors + Silhouette contour residuals.
"""

from collections import OrderedDict
import hashlib
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares
import maya.cmds as cmds

import maya_geotracker.state as state_mod
from maya_geotracker import camera_utils, mesh_presets


_BGR_CACHE: "OrderedDict[Tuple[str, int, int, int], np.ndarray]" = OrderedDict()
_MAX_BGR_CACHE = 16
_XFEAT_ENGINE_CACHE = None


def clear_rigid_caches() -> None:
    """Free cached BGR frames and XFeat feature maps from RAM."""
    _BGR_CACHE.clear()
    if _XFEAT_ENGINE_CACHE is not None and hasattr(_XFEAT_ENGINE_CACHE, "clear_cache"):
        _XFEAT_ENGINE_CACHE.clear_cache()


def is_xfeat_available() -> Tuple[bool, str]:
    """Return whether ONNX Runtime + `assets/xfeat.onnx` are available."""
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        return False, "onnxruntime not installed (using OpenCV AKAZE fallback)."
    path = getattr(mesh_presets, "XFEAT_ONNX", "")
    if not path or not os.path.isfile(path):
        return False, "Missing assets/xfeat.onnx (using OpenCV AKAZE fallback)."
    return True, "XFeat ONNX Ready"


def _get_frame_bgr(
    image_plane: Optional[str],
    frame: int,
    img_w: int,
    img_h: int,
    fallback_gray: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Load BGR plate frame resized to `(img_w, img_h)` with bounded LRU cache."""
    if image_plane and cmds.objExists(image_plane):
        base_key = cmds.getAttr(f"{image_plane}.imageName") or image_plane
        key = (str(base_key), int(frame), int(img_w), int(img_h))
        if key in _BGR_CACHE:
            bgr = _BGR_CACHE.pop(key)
            _BGR_CACHE[key] = bgr
            return bgr

        from maya_geotracker import tracker
        path = tracker.resolve_image_path_for_frame(image_plane, int(frame))
        if path:
            bgr = cv2.imread(path, cv2.IMREAD_COLOR)
            if bgr is not None:
                if bgr.shape[1] != img_w or bgr.shape[0] != img_h:
                    bgr = cv2.resize(bgr, (int(img_w), int(img_h)), interpolation=cv2.INTER_AREA)
                _BGR_CACHE[key] = bgr
                while len(_BGR_CACHE) > _MAX_BGR_CACHE:
                    _BGR_CACHE.popitem(last=False)
                return bgr

    if fallback_gray is not None:
        return cv2.cvtColor(fallback_gray, cv2.COLOR_GRAY2BGR)
    return None


# ---------------------------------------------------------------------------
# XFeat ONNX Neural Feature Engine (with AKAZE CPU Fallback)
# ---------------------------------------------------------------------------

class XFeatEngine:
    """Lazy-loaded XFeat ONNX feature extractor (`800x600` aspect-preserving pad + LRU cache)."""

    NATIVE_W = 800
    NATIVE_H = 600

    def __init__(self, model_path: str, max_cache: int = 20):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(8, max(2, os.cpu_count() or 4))
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self._inp_name = self._sess.get_inputs()[0].name
        self._feat_cache: "OrderedDict[Tuple, Tuple[np.ndarray, np.ndarray, np.ndarray]]" = OrderedDict()
        self._max_cache = int(max_cache)
        self.is_onnx = True

    def clear_cache(self) -> None:
        self._feat_cache.clear()

    @staticmethod
    def _make_key(bgr_img: np.ndarray, roi: Optional[Tuple[int, int, int, int]], cache_key: Optional[str]) -> Tuple:
        roi_t = tuple(int(v) for v in roi) if roi is not None else None
        if cache_key:
            return (str(cache_key), bgr_img.shape[1], bgr_img.shape[0], roi_t)
        thumb = cv2.resize(bgr_img, (24, 24), interpolation=cv2.INTER_AREA)
        digest = hashlib.md5(thumb.tobytes()).hexdigest()
        return (digest, bgr_img.shape[1], bgr_img.shape[0], roi_t)

    def extract(
        self,
        bgr_img: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None,
        top_k: int = 2048,
        cache_key: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract `(kpts_xy (N,2), desc (N,64), scores (N,))` in full-image pixel coords."""
        key = self._make_key(bgr_img, roi, cache_key)
        if key in self._feat_cache:
            val = self._feat_cache.pop(key)
            self._feat_cache[key] = val
            return val

        h, w = bgr_img.shape[:2]
        if roi is not None:
            x0, y0, x1, y1 = [int(v) for v in roi]
            x0 = max(0, min(w - 16, x0))
            y0 = max(0, min(h - 16, y0))
            x1 = max(x0 + 16, min(w, x1))
            y1 = max(y0 + 16, min(h, y1))
            crop = bgr_img[y0:y1, x0:x1]
        else:
            x0, y0 = 0, 0
            crop = bgr_img

        ch, cw = crop.shape[:2]
        # DavideCatto/XFeat-ONNX outputs pixel coords calibrated to 800x600;
        # uniform scaling into top-left of 800x600 preserves aspect ratio and rotation invariance.
        sc = min(float(self.NATIVE_W) / float(max(1, cw)), float(self.NATIVE_H) / float(max(1, ch)))
        nw = max(32, min(self.NATIVE_W, int(round(cw * sc))))
        nh = max(32, min(self.NATIVE_H, int(round(ch * sc))))
        interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(crop, (nw, nh), interpolation=interp)

        canvas = np.zeros((self.NATIVE_H, self.NATIVE_W, 3), dtype=np.float32)
        canvas[:nh, :nw, :] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        tensor = np.transpose(canvas, (2, 0, 1))[None, ...].astype(np.float32)

        kpts, desc, scores = self._sess.run(None, {self._inp_name: tensor})
        kpts = np.asarray(kpts, dtype=np.float32).reshape(-1, 2)
        desc = np.asarray(desc, dtype=np.float32)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)

        if len(kpts) > 0:
            inside = (
                (kpts[:, 0] >= 1.0)
                & (kpts[:, 0] < float(nw - 1))
                & (kpts[:, 1] >= 1.0)
                & (kpts[:, 1] < float(nh - 1))
                & (scores > 0.0)
            )
            kpts = kpts[inside]
            desc = desc[inside]
            scores = scores[inside]

        if len(kpts) > top_k:
            order = np.argpartition(scores, -top_k)[-top_k:]
            order = order[np.argsort(scores[order])[::-1]]
            kpts = kpts[order]
            desc = desc[order]
            scores = scores[order]

        if len(kpts) > 0:
            inv_sc = 1.0 / max(1e-6, sc)
            kpts = kpts.copy()
            kpts[:, 0] = kpts[:, 0] * inv_sc + float(x0)
            kpts[:, 1] = kpts[:, 1] * inv_sc + float(y0)
            norms = np.linalg.norm(desc, axis=1, keepdims=True)
            desc = np.divide(desc, np.maximum(norms, 1e-8))
        else:
            kpts = np.empty((0, 2), dtype=np.float32)
            desc = np.empty((0, 64), dtype=np.float32)
            scores = np.empty((0,), dtype=np.float32)

        out = (kpts, desc, scores)
        self._feat_cache[key] = out
        while len(self._feat_cache) > self._max_cache:
            self._feat_cache.popitem(last=False)
        return out


class _AKAZEFallbackEngine:
    """OpenCV AKAZE fallback when `onnxruntime` or `assets/xfeat.onnx` is unavailable."""

    def __init__(self, max_cache: int = 20):
        self._akaze = cv2.AKAZE_create()
        self._feat_cache: "OrderedDict[Tuple, Tuple[np.ndarray, np.ndarray, np.ndarray]]" = OrderedDict()
        self._max_cache = int(max_cache)
        self.is_onnx = False

    def clear_cache(self) -> None:
        self._feat_cache.clear()

    def extract(
        self,
        bgr_img: np.ndarray,
        roi: Optional[Tuple[int, int, int, int]] = None,
        top_k: int = 1500,
        cache_key: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        roi_t = tuple(int(v) for v in roi) if roi is not None else None
        key = (str(cache_key or id(bgr_img)), bgr_img.shape[1], bgr_img.shape[0], roi_t)
        if cache_key and key in self._feat_cache:
            val = self._feat_cache.pop(key)
            self._feat_cache[key] = val
            return val

        h, w = bgr_img.shape[:2]
        if roi is not None:
            x0, y0, x1, y1 = [int(v) for v in roi]
            x0, y0 = max(0, min(w - 16, x0)), max(0, min(h - 16, y0))
            x1, y1 = max(x0 + 16, min(w, x1)), max(y0 + 16, min(h, y1))
            crop = bgr_img[y0:y1, x0:x1]
        else:
            x0, y0, crop = 0, 0, bgr_img

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        kps, desc = self._akaze.detectAndCompute(gray, None)
        if not kps or desc is None or len(kps) == 0:
            return (
                np.empty((0, 2), dtype=np.float32),
                np.empty((0, 61), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )

        pts = np.array([[kp.pt[0] + x0, kp.pt[1] + y0] for kp in kps], dtype=np.float32)
        scores = np.array([kp.response for kp in kps], dtype=np.float32)
        # Unpack binary AKAZE bits into centered float32 vectors for cosine MNN matching
        bits = np.unpackbits(desc, axis=1).astype(np.float32) * 2.0 - 1.0
        norms = np.linalg.norm(bits, axis=1, keepdims=True)
        bits = np.divide(bits, np.maximum(norms, 1e-8))

        if len(pts) > top_k:
            order = np.argpartition(scores, -top_k)[-top_k:]
            pts, bits, scores = pts[order], bits[order], scores[order]

        out = (pts, bits, scores)
        if cache_key:
            self._feat_cache[key] = out
            while len(self._feat_cache) > self._max_cache:
                self._feat_cache.popitem(last=False)
        return out


def get_xfeat_engine():
    """Return cached XFeat ONNX engine, or AKAZE fallback if ONNX is unavailable."""
    global _XFEAT_ENGINE_CACHE
    if _XFEAT_ENGINE_CACHE is not None:
        return _XFEAT_ENGINE_CACHE
    ok, _msg = is_xfeat_available()
    if ok:
        try:
            _XFEAT_ENGINE_CACHE = XFeatEngine(mesh_presets.XFEAT_ONNX)
            return _XFEAT_ENGINE_CACHE
        except Exception:
            pass
    _XFEAT_ENGINE_CACHE = _AKAZEFallbackEngine()
    return _XFEAT_ENGINE_CACHE


def match_descriptors_mnn(
    desc0: np.ndarray,
    desc1: np.ndarray,
    min_sim: float = 0.78,
    fallback_sim: float = 0.70,
    max_spatial_px: Optional[float] = None,
    pts0_pred: Optional[np.ndarray] = None,
    pts1: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mutual Nearest Neighbor cosine matching with optional spatial gating."""
    n0 = len(desc0)
    n1 = len(desc1)
    if n0 == 0 or n1 == 0:
        return (
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.float32),
        )

    sim = desc0 @ desc1.T
    if max_spatial_px is not None and pts0_pred is not None and pts1 is not None:
        d2 = np.sum((pts0_pred[:, None, :] - pts1[None, :, :]) ** 2, axis=2)
        sim = np.where(d2 <= float(max_spatial_px) ** 2, sim, -1.0)

    i0 = np.argmax(sim, axis=1)
    i1 = np.argmax(sim, axis=0)
    idx0_all = np.arange(n0, dtype=np.int32)
    best_sim = sim[idx0_all, i0]
    mutual = (i1[i0] == idx0_all) & (best_sim > -0.5)

    mask = mutual & (best_sim >= float(min_sim))
    if int(np.sum(mask)) < 12 and fallback_sim < min_sim:
        mask = mutual & (best_sim >= float(fallback_sim))

    return idx0_all[mask], i0[mask].astype(np.int32), best_sim[mask].astype(np.float32)


# ---------------------------------------------------------------------------
# SRT3D-Style 3D Color Region Model & Silhouette Contour Tracker
# ---------------------------------------------------------------------------

class ColorRegionModel:
    """16x16x16 RGB foreground/background histogram with EMA temporal adaptation."""

    N_BINS = 4096

    def __init__(self) -> None:
        self.p_fg: Optional[np.ndarray] = None
        self.p_bg: Optional[np.ndarray] = None

    @staticmethod
    def _bgr_to_bins(bgr_flat: np.ndarray) -> np.ndarray:
        if len(bgr_flat) == 0:
            return np.empty((0,), dtype=np.int32)
        b = (bgr_flat[:, 0].astype(np.int32) >> 4)
        g = (bgr_flat[:, 1].astype(np.int32) >> 4)
        r = (bgr_flat[:, 2].astype(np.int32) >> 4)
        return (b << 8) + (g << 4) + r

    def update(
        self,
        bgr_img: np.ndarray,
        mesh_mask_u8: np.ndarray,
        occ_mask_2d: Optional[np.ndarray] = None,
        mask_is_target: bool = False,
        alpha: float = 0.14,
    ) -> bool:
        """Update foreground/background RGB distributions from projected mesh mask."""
        if not np.any(mesh_mask_u8 > 127):
            return False

        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.erode(mesh_mask_u8, k_erode) > 127
        if int(np.sum(fg_mask)) < 64:
            fg_mask = mesh_mask_u8 > 127

        k_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
        bg_mask = (cv2.dilate(mesh_mask_u8, k_outer) > 127) & (cv2.dilate(mesh_mask_u8, k_inner) <= 127)

        if occ_mask_2d is not None:
            if mask_is_target:
                # occ_mask_2d == 0 marks the target foreground object; != 0 is known background
                fg_mask &= (occ_mask_2d == 0)
                bg_mask &= (occ_mask_2d > 0)
            else:
                fg_mask &= (occ_mask_2d == 0)
                bg_mask &= (occ_mask_2d == 0)

        fg_px = bgr_img[fg_mask]
        bg_px = bgr_img[bg_mask]
        if len(fg_px) < 32 or len(bg_px) < 32:
            return False

        fg_hist = np.bincount(self._bgr_to_bins(fg_px), minlength=self.N_BINS).astype(np.float32) + 0.5
        bg_hist = np.bincount(self._bgr_to_bins(bg_px), minlength=self.N_BINS).astype(np.float32) + 0.5
        fg_hist /= float(fg_hist.sum())
        bg_hist /= float(bg_hist.sum())

        if self.p_fg is None or self.p_bg is None:
            self.p_fg = fg_hist
            self.p_bg = bg_hist
        else:
            a = float(np.clip(alpha, 0.01, 1.0))
            self.p_fg = (1.0 - a) * self.p_fg + a * fg_hist
            self.p_bg = (1.0 - a) * self.p_bg + a * bg_hist
        return True

    def posterior_for_bgr(self, bgr_flat: np.ndarray) -> np.ndarray:
        """Return P(foreground | BGR) in [0, 1] for an (N, 3) uint8 pixel array."""
        if self.p_fg is None or self.p_bg is None or len(bgr_flat) == 0:
            return np.full((len(bgr_flat),), 0.5, dtype=np.float32)
        bins = self._bgr_to_bins(bgr_flat)
        pf = self.p_fg[bins]
        pb = self.p_bg[bins]
        return pf / (pf + pb + 1e-6)


class RigidTrackSession:
    """Per-track-run state storing Keyframe Anchor Bank + ColorRegionModel."""

    MAX_ANCHORS = 8

    def __init__(self) -> None:
        self.anchors: List[dict] = []
        self.region_model = ColorRegionModel()

    @staticmethod
    def _view_dir_obj(R_cv: np.ndarray) -> np.ndarray:
        v = -R_cv.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-8 else v

    def maybe_add_anchor(
        self,
        frame: int,
        R_cv: np.ndarray,
        t_cv: np.ndarray,
        obj_pts: np.ndarray,
        desc: np.ndarray,
        is_pinned: bool = False,
        min_angle_deg: float = 28.0,
    ) -> None:
        if len(obj_pts) < 20 or len(desc) < 20:
            return
        for a in self.anchors:
            if a["frame"] == int(frame):
                return

        vdir = self._view_dir_obj(R_cv)
        if self.anchors and not is_pinned:
            cos_max = max(float(np.clip(np.dot(vdir, a["view_dir_obj"]), -1.0, 1.0)) for a in self.anchors)
            angle_deg = float(np.degrees(np.arccos(cos_max)))
            if angle_deg < min_angle_deg:
                return

        entry = {
            "frame": int(frame),
            "R_cv": R_cv.copy(),
            "t_cv": t_cv.reshape(3, 1).copy(),
            "obj_pts": obj_pts.copy(),
            "desc": desc.copy(),
            "view_dir_obj": vdir,
            "is_pinned": bool(is_pinned),
        }
        self.anchors.append(entry)
        if len(self.anchors) > self.MAX_ANCHORS:
            # Drop oldest non-pinned anchor first (keep anchor[0] start keyframe if possible)
            drop_idx = None
            for idx in range(1, len(self.anchors) - 1):
                if not self.anchors[idx]["is_pinned"]:
                    drop_idx = idx
                    break
            if drop_idx is None:
                drop_idx = 1 if len(self.anchors) > 2 else 0
            self.anchors.pop(drop_idx)

    def get_best_anchor(self, R_cur: np.ndarray, skip_frame: int, max_angle_deg: float = 42.0) -> Optional[dict]:
        if not self.anchors:
            return None
        vdir = self._view_dir_obj(R_cur)
        best = None
        best_ang = float(max_angle_deg)
        for a in self.anchors:
            if a["frame"] == int(skip_frame):
                continue
            cos_v = float(np.clip(np.dot(vdir, a["view_dir_obj"]), -1.0, 1.0))
            ang = float(np.degrees(np.arccos(cos_v)))
            if ang <= best_ang:
                best_ang = ang
                best = a
        return best


# ---------------------------------------------------------------------------
# ROI, Silhouette Contour Extraction & 1D Correspondence Search
# ---------------------------------------------------------------------------

def _compute_mesh_roi(
    mesh_mask_u8: np.ndarray,
    img_w: int,
    img_h: int,
    track_mode: str,
) -> Optional[Tuple[int, int, int, int]]:
    """Compute a 64px-quantized padded ROI around `mesh_mask_u8`, or None for full frame."""
    if track_mode == "camera":
        return None
    ys, xs = np.where(mesh_mask_u8 > 127)
    if len(xs) < 64:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    pad = max(96, int(round(0.35 * max(bw, bh))))

    qx0 = max(0, ((x0 - pad) // 64) * 64)
    qy0 = max(0, ((y0 - pad) // 64) * 64)
    qx1 = min(img_w, ((x1 + pad + 63) // 64) * 64)
    qy1 = min(img_h, ((y1 + pad + 63) // 64) * 64)

    area_ratio = float((qx1 - qx0) * (qy1 - qy0)) / float(max(1, img_w * img_h))
    if area_ratio >= 0.72:
        return None
    return (qx0, qy0, qx1, qy1)


def _extract_silhouette_contours(
    mesh_transform: str,
    camera_transform: str,
    R_cur: np.ndarray,
    t_cur: np.ndarray,
    K_img: np.ndarray,
    img_w: int,
    img_h: int,
    dist_coeffs: Optional[np.ndarray] = None,
    excluded_faces: Optional[List[int]] = None,
    occ_mask_2d: Optional[np.ndarray] = None,
    mask_is_target: bool = False,
    occlusion_meshes: Optional[List[str]] = None,
    num_samples: int = 96,
    inward_px: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample silhouette contour points, outward 2D normals, and raycasted 3D surface points."""
    from maya_geotracker import tracker

    m_proj = tracker._build_mesh_mask(
        mesh_transform,
        camera_transform,
        K_img,
        img_w,
        img_h,
        erode_px=0,
        excluded_faces=excluded_faces,
        force_full_res=True,
        override_pose=(R_cur, t_cur),
    )
    contours, _ = cv2.findContours(m_proj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    valid_contours = []
    lengths = []
    for c in contours:
        if len(c) < 16:
            continue
        arc = float(cv2.arcLength(c, True))
        if arc >= 40.0:
            valid_contours.append(c.reshape(-1, 2))
            lengths.append(arc)

    if not valid_contours:
        empty3 = np.empty((0, 3), dtype=np.float64)
        empty2 = np.empty((0, 2), dtype=np.float64)
        return empty3, empty2, empty2

    total_arc = sum(lengths)
    sampled_pts: List[np.ndarray] = []
    sampled_nrm: List[np.ndarray] = []

    for c_pts, arc in zip(valid_contours, lengths):
        n_c = max(6, int(round(num_samples * (arc / total_arc))))
        m = len(c_pts)
        idx = np.linspace(0, m - 1, n_c, endpoint=False, dtype=np.int32)
        k = max(2, min(8, m // 24))
        p_prev = c_pts[(idx - k) % m].astype(np.float64)
        p_next = c_pts[(idx + k) % m].astype(np.float64)
        tang = p_next - p_prev
        nrm = np.column_stack([tang[:, 1], -tang[:, 0]])
        lens = np.linalg.norm(nrm, axis=1, keepdims=True)
        valid_n = lens[:, 0] > 1e-6
        nrm = np.divide(nrm, np.where(valid_n[:, None], lens, 1.0))

        pts_c = c_pts[idx].astype(np.float64)
        # Ensure normal points strictly OUTWARD from projected mesh mask
        probe_x = np.clip(np.round(pts_c[:, 0] + 2.0 * nrm[:, 0]).astype(np.int32), 0, img_w - 1)
        probe_y = np.clip(np.round(pts_c[:, 1] + 2.0 * nrm[:, 1]).astype(np.int32), 0, img_h - 1)
        flip = m_proj[probe_y, probe_x] > 127
        nrm[flip] *= -1.0

        keep = valid_n & (pts_c[:, 0] >= 4) & (pts_c[:, 0] < img_w - 4) & (pts_c[:, 1] >= 4) & (pts_c[:, 1] < img_h - 4)
        if occ_mask_2d is not None and not mask_is_target:
            px_i = np.clip(np.round(pts_c[:, 0]).astype(np.int32), 0, img_w - 1)
            py_i = np.clip(np.round(pts_c[:, 1]).astype(np.int32), 0, img_h - 1)
            keep &= (occ_mask_2d[py_i, px_i] == 0)

        if np.any(keep):
            sampled_pts.append(pts_c[keep])
            sampled_nrm.append(nrm[keep])

    if not sampled_pts:
        empty3 = np.empty((0, 3), dtype=np.float64)
        empty2 = np.empty((0, 2), dtype=np.float64)
        return empty3, empty2, empty2

    pts_all = np.vstack(sampled_pts)
    nrm_all = np.vstack(sampled_nrm)

    # Step slightly inward so raycast hits the mesh interior just inside the grazing silhouette
    pts_inward = pts_all - float(inward_px) * nrm_all
    obj_pts, _img_hit, valid_idx = tracker.raycast_2d_points_to_mesh(
        pts_inward,
        mesh_transform,
        camera_transform,
        K_img,
        excluded_faces=excluded_faces,
        occlusion_meshes=occlusion_meshes,
        dist_coeffs=dist_coeffs,
        min_ndotv=-1.0,
        return_normals=False,
        override_pose=(R_cur, t_cur),
    )
    if len(obj_pts) == 0:
        empty3 = np.empty((0, 3), dtype=np.float64)
        empty2 = np.empty((0, 2), dtype=np.float64)
        return empty3, empty2, empty2

    return obj_pts, pts_all[valid_idx], nrm_all[valid_idx]


def _find_contour_correspondences(
    pts_2d: np.ndarray,
    normals_2d: np.ndarray,
    bgr_next: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    region_model: ColorRegionModel,
    search_radius_px: int,
    occ_next: Optional[np.ndarray] = None,
    mask_is_target: bool = False,
    return_offsets: bool = False,
):
    """Vectorized 1D normal-line search combining region posterior step + directional gradient."""
    m = len(pts_2d)
    if m == 0:
        empty_b = np.empty((0,), dtype=bool)
        empty_2 = np.empty((0, 2), dtype=np.float64)
        empty_w = np.empty((0,), dtype=np.float64)
        if return_offsets:
            return empty_b, empty_2, empty_w, np.empty((0,), dtype=np.float64)
        return empty_b, empty_2, empty_w

    h, w = bgr_next.shape[:2]
    L = max(4, int(search_radius_px))
    s_grid = np.arange(-L, L + 1, dtype=np.float64)  # (S,)
    S = len(s_grid)

    xs = pts_2d[:, 0:1] + normals_2d[:, 0:1] * s_grid[None, :]
    ys = pts_2d[:, 1:2] + normals_2d[:, 1:2] * s_grid[None, :]
    ix = np.clip(np.round(xs).astype(np.int32), 0, w - 1)
    iy = np.clip(np.round(ys).astype(np.int32), 0, h - 1)

    if mask_is_target and occ_next is not None:
        P = (occ_next[iy, ix] == 0).astype(np.float32)
    else:
        P = region_model.posterior_for_bgr(bgr_next[iy, ix].reshape(-1, 3)).reshape(m, S)

    gx_s = grad_x[iy, ix]
    gy_s = grad_y[iy, ix]
    dir_grad = np.abs(gx_s * normals_2d[:, 0:1] + gy_s * normals_2d[:, 1:2]).astype(np.float32)
    g_max = np.maximum(np.max(dir_grad, axis=1, keepdims=True), 18.0)
    E = dir_grad / g_max

    half_w = min(5, max(3, L // 4))
    # Prefix sum for O(1) mean of inside [s-half_w : s] vs outside [s+1 : s+1+half_w]
    csum = np.pad(np.cumsum(P, axis=1, dtype=np.float32), ((0, 0), (1, 0)))
    centers = np.arange(half_w, S - half_w)
    fg_mean = (csum[:, centers] - csum[:, centers - half_w]) / float(half_w)
    bg_mean = (csum[:, centers + half_w + 1] - csum[:, centers + 1]) / float(half_w)
    step_score = fg_mean - bg_mean  # > 0 means inside=FG, outside=BG!

    s_cent = s_grid[centers]
    prior_pen = 0.002 * ((s_cent / float(max(1, L))) ** 2).astype(np.float32)[None, :]
    edge_cent = E[:, centers]

    if mask_is_target:
        score = 0.90 * step_score + 0.10 * edge_cent - prior_pen
        min_score = 0.30
    else:
        score = 0.72 * step_score + 0.28 * edge_cent - prior_pen
        min_score = 0.20

    best_k = np.argmax(score, axis=1)
    rows = np.arange(m)
    best_score = score[rows, best_k]

    # Parabolic sub-pixel peak refinement
    sub_offset = np.zeros(m, dtype=np.float64)
    n_c = score.shape[1]
    mid = (best_k > 0) & (best_k < n_c - 1)
    if np.any(mid):
        r_m = rows[mid]
        k_m = best_k[mid]
        s_l = score[r_m, k_m - 1]
        s_c = score[r_m, k_m]
        s_r = score[r_m, k_m + 1]
        denom = 2.0 * (s_l - 2.0 * s_c + s_r)
        ok_p = np.abs(denom) > 1e-5
        delta = np.zeros_like(denom)
        delta[ok_p] = np.clip((s_l[ok_p] - s_r[ok_p]) / denom[ok_p], -0.5, 0.5)
        sub_offset[mid] = delta

    best_s = s_cent[best_k] + sub_offset
    target_2d = pts_2d + normals_2d * best_s[:, None]

    valid = (
        (best_score >= min_score)
        & (target_2d[:, 0] >= 1.0)
        & (target_2d[:, 0] < float(w - 1))
        & (target_2d[:, 1] >= 1.0)
        & (target_2d[:, 1] < float(h - 1))
    )
    if occ_next is not None and not mask_is_target:
        tx = np.clip(np.round(target_2d[:, 0]).astype(np.int32), 0, w - 1)
        ty = np.clip(np.round(target_2d[:, 1]).astype(np.int32), 0, h - 1)
        valid &= (occ_next[ty, tx] == 0)

    weights = np.clip(best_score.astype(np.float64), 0.25, 1.0)
    if return_offsets:
        return valid, target_2d, weights, best_s
    return valid, target_2d, weights


# ---------------------------------------------------------------------------
# Joint Soft-L1 6-DoF Pose Solver (Features + Keyframe Anchors + Silhouette)
# ---------------------------------------------------------------------------

def _refine_pose_joint_lm(
    K: np.ndarray,
    rvec_init: np.ndarray,
    tvec_init: np.ndarray,
    rvec_prev: np.ndarray,
    tvec_prev: np.ndarray,
    dist_coeffs: Optional[np.ndarray] = None,
    obj_feat: Optional[np.ndarray] = None,
    img_feat: Optional[np.ndarray] = None,
    w_feat: Optional[np.ndarray] = None,
    obj_anchor: Optional[np.ndarray] = None,
    img_anchor: Optional[np.ndarray] = None,
    w_anchor: float = 1.35,
    obj_sil: Optional[np.ndarray] = None,
    target_sil: Optional[np.ndarray] = None,
    normals_sil: Optional[np.ndarray] = None,
    w_sil: Optional[np.ndarray] = None,
    sil_scale: float = 1.0,
    estimate_focal_step: bool = False,
    reg_rot: float = 0.25,
    reg_z: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Solve 6-DoF pose jointly across 2D features, Keyframe Anchors, and 1D contour normals."""
    rp = rvec_prev.reshape(3)
    tp = tvec_prev.reshape(3)

    has_feat = obj_feat is not None and len(obj_feat) > 0
    has_anch = obj_anchor is not None and len(obj_anchor) > 0
    has_sil = obj_sil is not None and len(obj_sil) > 0

    if not (has_feat or has_anch or has_sil):
        return rvec_init.reshape(3, 1), tvec_init.reshape(3, 1), 1.0

    # Pack all 3D points into one batched cv2.projectPoints call per residual eval
    chunks = []
    n_f = len(obj_feat) if has_feat else 0
    n_a = len(obj_anchor) if has_anch else 0
    n_s = len(obj_sil) if has_sil else 0
    if n_f:
        chunks.append(obj_feat)
    if n_a:
        chunks.append(obj_anchor)
    if n_s:
        chunks.append(obj_sil)
    all_obj = np.vstack(chunks).astype(np.float64)

    wf = w_feat[:, None] if (n_f and w_feat is not None) else 1.0
    ws = (w_sil * float(sil_scale)) if (n_s and w_sil is not None) else float(sil_scale)

    def _eval_res(rv: np.ndarray, tv: np.ndarray, f_sc: float) -> np.ndarray:
        if estimate_focal_step:
            K_t = K.copy()
            K_t[0, 0] *= f_sc
            K_t[1, 1] *= f_sc
        else:
            K_t = K
        proj, _ = cv2.projectPoints(all_obj, rv.reshape(3, 1), tv.reshape(3, 1), K_t, dist_coeffs)
        proj = proj.reshape(-1, 2)

        parts = []
        cursor = 0
        if n_f:
            rf = (proj[cursor:cursor + n_f] - img_feat) * wf
            parts.append(rf.ravel())
            cursor += n_f
        if n_a:
            ra = (proj[cursor:cursor + n_a] - img_anchor) * float(w_anchor)
            parts.append(ra.ravel())
            cursor += n_a
        if n_s:
            diff_s = proj[cursor:cursor + n_s] - target_sil
            rs = np.sum(diff_s * normals_sil, axis=1) * ws
            parts.append(rs)

        reg = np.array([
            (tv[2] - tp[2]) * float(reg_z),
            (rv[0] - rp[0]) * float(reg_rot),
            (rv[1] - rp[1]) * float(reg_rot),
            (rv[2] - rp[2]) * float(reg_rot),
        ], dtype=np.float64)
        parts.append(reg)
        if estimate_focal_step:
            parts.append(np.array([(f_sc - 1.0) * 1.5], dtype=np.float64))
        return np.concatenate(parts)

    if estimate_focal_step:
        x0 = np.concatenate([rvec_init.reshape(3), tvec_init.reshape(3), [1.0]])
        res = least_squares(
            lambda p: _eval_res(p[:3], p[3:6], float(np.clip(p[6], 0.92, 1.08))),
            x0,
            method="trf",
            loss="soft_l1",
            f_scale=1.5,
            max_nfev=45,
        )
        f_scale = float(np.clip(res.x[6], 0.92, 1.08))
        return res.x[:3].reshape(3, 1), res.x[3:6].reshape(3, 1), f_scale

    x0 = np.concatenate([rvec_init.reshape(3), tvec_init.reshape(3)])
    res = least_squares(
        lambda p: _eval_res(p[:3], p[3:6], 1.0),
        x0,
        method="trf",
        loss="soft_l1",
        f_scale=1.0 if has_feat else 1.5,
        max_nfev=45,
    )
    return res.x[:3].reshape(3, 1), res.x[3:6].reshape(3, 1), 1.0


# ---------------------------------------------------------------------------
# Unified Step Pose Solver for Hybrid XFeat, Silhouette, and Hybrid Full
# ---------------------------------------------------------------------------

def _run_lk_flow_step(
    mesh_transform: str,
    camera_transform: str,
    gray_prev: np.ndarray,
    gray_next: np.ndarray,
    K_prev: np.ndarray,
    state: state_mod.GeoTrackerState,
    occ_prev: Optional[np.ndarray],
    occ_next: Optional[np.ndarray],
    dist_coeffs: Optional[np.ndarray],
    override_prev_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run Bidirectional Pyramidal LK Optical Flow on Shi-Tomasi mesh features."""
    from maya_geotracker import tracker

    img_h, img_w = gray_prev.shape[:2]
    obj_pts, img_pts_prev = tracker.sample_feature_mesh_points(
        mesh_transform,
        camera_transform,
        gray_prev,
        K_prev,
        max_features=320,
        excluded_faces=state.excluded_faces,
        occ_mask_2d=occ_prev,
        occlusion_meshes=state.occlusion_meshes,
        dist_coeffs=dist_coeffs,
        override_pose=override_prev_pose,
    )
    if len(obj_pts) < 6:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    p0 = img_pts_prev.reshape(-1, 1, 2).astype(np.float32)
    win_sz = (25, 25) if img_w >= 1200 else (21, 21)
    lk_params = dict(
        winSize=win_sz,
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, 0.005),
    )
    p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray_next, p0, None, **lk_params)
    if p1 is None or st_fwd is None:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.float64)
    p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray_next, gray_prev, p1, None, **lk_params)
    if p0_back is None or st_bwd is None:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    fb_err = np.linalg.norm((p0 - p0_back).reshape(-1, 2), axis=1)
    good = (st_fwd.flatten() == 1) & (st_bwd.flatten() == 1) & (fb_err < 0.85)
    if int(np.sum(good)) < 10:
        good = (st_fwd.flatten() == 1) & (st_bwd.flatten() == 1) & (fb_err < 2.0)

    if occ_next is not None:
        pts_n = p1.reshape(-1, 2)
        ux = np.clip(np.round(pts_n[:, 0]).astype(np.int32), 0, img_w - 1)
        vy = np.clip(np.round(pts_n[:, 1]).astype(np.int32), 0, img_h - 1)
        good &= (occ_next[vy, ux] == 0)

    return obj_pts[good], p1.reshape(-1, 2)[good].astype(np.float64)


def solve_rigid_step_pose(
    mesh_transform: str,
    camera_transform: str,
    gray_prev: np.ndarray,
    gray_next: np.ndarray,
    frame_prev: int,
    frame_next: int,
    override_prev_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    track_mode: str = "object",
    img_plane: Optional[str] = None,
    session: Optional[RigidTrackSession] = None,
) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray], float, int, str]:
    """Solve next-frame 6-DoF rigid pose using `state.track_engine` (`hybrid_xfeat`, `silhouette`, `hybrid_full`)."""
    from maya_geotracker import tracker

    state = state_mod.GeoTrackerState.instance()
    engine_mode = str(getattr(state, "track_engine", "hybrid_xfeat") or "hybrid_xfeat")
    if session is None:
        session = RigidTrackSession()

    img_h, img_w = gray_prev.shape[:2]
    cmds.currentTime(frame_prev, edit=True)
    if override_prev_pose is not None:
        camera_utils.apply_cv_pose(
            mesh_transform, camera_transform, override_prev_pose[0], override_prev_pose[1], track_mode=track_mode
        )
    K_prev = tracker.get_image_plate_intrinsics(camera_transform, img_w, img_h)
    R_prev, t_prev = camera_utils.get_object_to_cv_cam(mesh_transform, camera_transform)
    dist_coeffs = camera_utils.get_dist_coeffs(state.lens_k1, state.lens_k2)

    occ_prev = (
        tracker.load_2d_occlusion_mask(
            state.mask_2d_path,
            frame_prev,
            img_w,
            img_h,
            invert=state.mask_2d_invert,
            strict_sequence=state.mask_2d_sequence_mode,
        )
        if state.mask_2d_path else None
    )
    occ_next = (
        tracker.load_2d_occlusion_mask(
            state.mask_2d_path,
            frame_next,
            img_w,
            img_h,
            invert=state.mask_2d_invert,
            strict_sequence=state.mask_2d_sequence_mode,
        )
        if state.mask_2d_path else None
    )

    bgr_prev = _get_frame_bgr(img_plane, frame_prev, img_w, img_h, fallback_gray=gray_prev)
    bgr_next = _get_frame_bgr(img_plane, frame_next, img_w, img_h, fallback_gray=gray_next)
    if bgr_prev is None or bgr_next is None:
        return False, None, None, 1.0, 0, f"Frame {frame_prev}->{frame_next}: Missing BGR plate image."

    mesh_mask_prev = tracker._build_mesh_mask(
        mesh_transform,
        camera_transform,
        K_prev,
        img_w,
        img_h,
        erode_px=0,
        excluded_faces=state.excluded_faces,
    )

    # Detect Smart Select (AI) / Chroma target-object mask synergy (Invert Mask = ON in Tab 2)
    mask_is_target = False
    if state.mask_2d_path and state.mask_2d_invert and occ_next is not None:
        fg_cnt = int(cv2.countNonZero((occ_next == 0).astype(np.uint8)))
        if 200 < fg_cnt < int(0.85 * img_w * img_h):
            mask_is_target = True

    use_xfeat = engine_mode in ("hybrid_xfeat", "hybrid_full")
    use_sil = engine_mode in ("silhouette", "hybrid_full")

    occ_prev_sil = occ_prev
    occ_next_sil = occ_next
    if use_sil and not mask_is_target:
        k_occ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
        if occ_prev is not None:
            occ_prev_sil = cv2.dilate(occ_prev, k_occ)
        if occ_next is not None:
            occ_next_sil = cv2.dilate(occ_next, k_occ)

    if use_sil:
        mesh_cnt = int(cv2.countNonZero(mesh_mask_prev))
        unocc_cnt = (
            int(cv2.countNonZero(((mesh_mask_prev > 127) & (occ_prev == 0)).astype(np.uint8)))
            if occ_prev is not None and not mask_is_target
            else mesh_cnt
        )
        if session.region_model.p_fg is None or unocc_cnt >= 0.30 * max(1, mesh_cnt):
            session.region_model.update(
                bgr_prev,
                mesh_mask_prev,
                occ_mask_2d=occ_prev,
                mask_is_target=mask_is_target,
                alpha=1.0 if session.region_model.p_fg is None else 0.06,
            )

    base_key = (cmds.getAttr(f"{img_plane}.imageName") if (img_plane and cmds.objExists(img_plane)) else "plate") or "plate"

    rvec_prev, _ = cv2.Rodrigues(R_prev)
    tvec_prev = t_prev.reshape(3, 1).copy()

    # ------------------------------------------------------------------
    # Stage 1: Sub-Pixel LK + XFeat ONNX Neural Matching + Keyframe Anchors
    # ------------------------------------------------------------------
    obj_feat = np.empty((0, 3), dtype=np.float64)
    img_feat = np.empty((0, 2), dtype=np.float64)
    w_feat = np.empty((0,), dtype=np.float64)
    obj_anch = np.empty((0, 3), dtype=np.float64)
    img_anch = np.empty((0, 2), dtype=np.float64)
    w_anchor = 0.30

    n_xfeat_matches = 0
    n_lk_matches = 0
    n_anchor_matches = 0
    xf_label = "XFeat"

    if use_xfeat:
        # 1A. Run sub-pixel Bidirectional LK first while Maya time is still at `frame_prev` (exact `R_prev, t_prev`!)
        lk_obj, lk_img = _run_lk_flow_step(
            mesh_transform, camera_transform, gray_prev, gray_next, K_prev, state, occ_prev, occ_next, dist_coeffs,
            override_prev_pose=(R_prev, t_prev),
        )
        n_lk_matches = len(lk_obj)
        median_lk_disp = 0.0
        if n_lk_matches >= 6:
            lk_p0, _ = cv2.projectPoints(lk_obj, rvec_prev, tvec_prev, K_prev, dist_coeffs)
            median_lk_disp = float(np.median(np.linalg.norm(lk_img - lk_p0.reshape(-1, 2), axis=1)))

        # Speed-invariant geometric LK health check (independent of pixel displacement speed)
        n_lk_inliers = 0
        lk_inlier_ratio = 0.0
        if n_lk_matches >= 12:
            ok_lk_pnp, _rv_lk, _tv_lk, inl_lk = cv2.solvePnPRansac(
                lk_obj,
                lk_img,
                K_prev,
                dist_coeffs,
                rvec=rvec_prev.copy(),
                tvec=tvec_prev.copy(),
                useExtrinsicGuess=True,
                iterationsCount=120,
                reprojectionError=2.0,
                confidence=0.99,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if (not ok_lk_pnp) or inl_lk is None or len(inl_lk) < 15:
                ok_lk_pnp, _rv_lk, _tv_lk, inl_lk = cv2.solvePnPRansac(
                    lk_obj,
                    lk_img,
                    K_prev,
                    dist_coeffs,
                    useExtrinsicGuess=False,
                    iterationsCount=120,
                    reprojectionError=2.0,
                    confidence=0.99,
                    flags=cv2.SOLVEPNP_EPNP,
                )
            if ok_lk_pnp and inl_lk is not None:
                n_lk_inliers = int(len(inl_lk))
                lk_inlier_ratio = float(n_lk_inliers) / float(max(1, n_lk_matches))
        lk_healthy = (n_lk_inliers >= 25) and (lk_inlier_ratio >= 0.40)

        xf = get_xfeat_engine()
        xf_label = "XFeat" if getattr(xf, "is_onnx", False) else "AKAZE"
        roi = _compute_mesh_roi(mesh_mask_prev, img_w, img_h, track_mode)

        is_pinned_prev = state.is_frame_pinned(frame_prev)
        can_add_anchor = is_pinned_prev or (len(session.anchors) == 0) or (lk_healthy and n_lk_inliers >= 40)
        need_xfeat_f2f = not (lk_healthy and n_lk_inliers >= 40)

        k0 = np.empty((0, 2), dtype=np.float32)
        d0 = np.empty((0, 64), dtype=np.float32)
        obj_k0 = np.empty((0, 3), dtype=np.float64)
        k0_3d_2d = np.empty((0, 2), dtype=np.float32)
        d0_3d = np.empty((0, 64), dtype=np.float32)

        if can_add_anchor or need_xfeat_f2f:
            k0, d0, _s0 = xf.extract(bgr_prev, roi=roi, cache_key=f"{base_key}:{frame_prev}")
            # Keep frame_prev keypoints lying inside unmasked mesh silhouette
            if len(k0) > 0:
                ux0 = np.clip(np.round(k0[:, 0]).astype(np.int32), 0, img_w - 1)
                vy0 = np.clip(np.round(k0[:, 1]).astype(np.int32), 0, img_h - 1)
                er_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                er_mask = cv2.erode(mesh_mask_prev, er_k)
                if cv2.countNonZero(er_mask) < 120:
                    er_mask = mesh_mask_prev
                in_mesh = er_mask[vy0, ux0] > 127
                if occ_prev is not None:
                    in_mesh &= (occ_prev[vy0, ux0] == 0)
                k0_m = k0[in_mesh]
                d0_m = d0[in_mesh]
            else:
                k0_m = np.empty((0, 2), dtype=np.float32)
                d0_m = np.empty((0, d0.shape[1] if d0.ndim == 2 else 64), dtype=np.float32)

            # Raycast matched-mesh XFeat points onto 3D surface at frame_prev
            if len(k0_m) >= 6:
                obj_k0, _img_k0, valid_k0 = tracker.raycast_2d_points_to_mesh(
                    k0_m,
                    mesh_transform,
                    camera_transform,
                    K_prev,
                    excluded_faces=state.excluded_faces,
                    occlusion_meshes=state.occlusion_meshes,
                    dist_coeffs=dist_coeffs,
                    min_ndotv=0.20,
                    return_normals=False,
                    override_pose=(R_prev, t_prev),
                )
                k0_3d_2d = k0_m[valid_k0]
                d0_3d = d0_m[valid_k0]

            # Register Keyframe Anchor only from trusted frames (pinned, first frame, or high-inlier LK)
            if can_add_anchor:
                session.maybe_add_anchor(
                    frame_prev,
                    R_prev,
                    t_prev,
                    obj_k0,
                    d0_3d,
                    is_pinned=is_pinned_prev,
                )

        if need_xfeat_f2f or len(session.anchors) > 0:
            k1, d1, _s1 = xf.extract(bgr_next, roi=roi, cache_key=f"{base_key}:{frame_next}")
        else:
            k1 = np.empty((0, 2), dtype=np.float32)
            d1 = np.empty((0, 64), dtype=np.float32)

        # Zero-motion / duplicate-frame guard: trust exact LK without noisy neural/anchor jitter
        if lk_healthy and median_lk_disp < 0.02:
            cmds.currentTime(frame_next, edit=True)
            K_next = tracker.get_image_plate_intrinsics(camera_transform, img_w, img_h)
            obj_feat = lk_obj
            img_feat = lk_img
            w_feat = np.ones(n_lk_matches, dtype=np.float64)
            rvec_cur, tvec_cur = rvec_prev.copy(), tvec_prev.copy()
            R_cur = R_prev.copy()
        else:
            # 1B. Match frame_prev -> frame_next via XFeat MNN only when LK needs backup (< 40 inliers or unhealthy)
            xf_obj = np.empty((0, 3), dtype=np.float64)
            xf_img = np.empty((0, 2), dtype=np.float64)
            xf_polished = np.empty((0,), dtype=bool)
            median_disp = median_lk_disp

            if need_xfeat_f2f and len(obj_k0) >= 6 and len(k1) >= 6:
                local_gate = max(48.0, 0.08 * float(max(img_w, img_h))) if lk_healthy else None
                idx0, idx1, _sims = match_descriptors_mnn(
                    d0_3d,
                    d1,
                    min_sim=0.78,
                    fallback_sim=0.70,
                    max_spatial_px=local_gate,
                    pts0_pred=k0_3d_2d if local_gate is not None else None,
                    pts1=k1 if local_gate is not None else None,
                )
                if len(idx0) < 12 and local_gate is not None:
                    idx0, idx1, _sims = match_descriptors_mnn(d0_3d, d1, min_sim=0.78, fallback_sim=0.70)

                if len(idx0) >= 6:
                    p0_m = k0_3d_2d[idx0].astype(np.float64)
                    p1_m = k1[idx1].astype(np.float64)
                    if occ_next is not None:
                        ux1 = np.clip(np.round(p1_m[:, 0]).astype(np.int32), 0, img_w - 1)
                        vy1 = np.clip(np.round(p1_m[:, 1]).astype(np.int32), 0, img_h - 1)
                        keep1 = occ_next[vy1, ux1] == 0
                        idx0, p0_m, p1_m = idx0[keep1], p0_m[keep1], p1_m[keep1]

                    if len(idx0) >= 6:
                        median_disp = float(np.median(np.linalg.norm(p1_m - p0_m, axis=1)))
                        polished = np.zeros(len(idx0), dtype=bool)
                        if median_disp < 14.0:
                            try:
                                p0_f32 = p0_m.reshape(-1, 1, 2).astype(np.float32)
                                p1_init = p1_m.reshape(-1, 1, 2).astype(np.float32)
                                p1_lk, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
                                    gray_prev, gray_next, p0_f32, p1_init,
                                    winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                                )
                                if p1_lk is not None and st_fwd is not None:
                                    p0_bk, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
                                        gray_next, gray_prev, p1_lk, None, winSize=(15, 15), maxLevel=2,
                                    )
                                    if p0_bk is not None and st_bwd is not None:
                                        fb_err = np.linalg.norm((p0_f32 - p0_bk).reshape(-1, 2), axis=1)
                                        shift_d = np.linalg.norm(p1_lk.reshape(-1, 2) - p1_m, axis=1)
                                        polished = (
                                            (st_fwd.flatten() == 1)
                                            & (st_bwd.flatten() == 1)
                                            & (fb_err < 0.85)
                                            & (shift_d <= 2.5)
                                        )
                                        p1_m[polished] = p1_lk.reshape(-1, 2)[polished]
                            except Exception:
                                pass

                        xf_obj = obj_k0[idx0]
                        xf_img = p1_m
                        xf_polished = polished
                        n_xfeat_matches = len(xf_obj)

            # 1C. Adaptive Fusion: preserve sub-pixel LK accuracy when healthy, let XFeat lead on fast/blur shots
            if lk_healthy:
                if n_lk_inliers >= 40:
                    # Sub-pixel LK already has dense geometric consensus: avoid 800x600 grid wobble
                    obj_feat, img_feat = lk_obj, lk_img
                    w_feat = np.ones(n_lk_matches, dtype=np.float64)
                elif n_xfeat_matches > 0:
                    if int(np.sum(xf_polished)) >= 12:
                        xf_use_obj = xf_obj[xf_polished]
                        xf_use_img = xf_img[xf_polished]
                        xf_w_val = 0.35
                    else:
                        xf_use_obj = xf_obj
                        xf_use_img = xf_img
                        xf_w_val = 0.20
                    obj_feat = np.vstack([lk_obj, xf_use_obj])
                    img_feat = np.vstack([lk_img, xf_use_img])
                    w_feat = np.concatenate([
                        np.ones(n_lk_matches, dtype=np.float64),
                        np.full(len(xf_use_obj), xf_w_val, dtype=np.float64),
                    ])
                else:
                    obj_feat, img_feat = lk_obj, lk_img
                    w_feat = np.ones(n_lk_matches, dtype=np.float64)
            else:
                if n_xfeat_matches > 0 and n_lk_matches > 0:
                    obj_feat = np.vstack([lk_obj, xf_obj])
                    img_feat = np.vstack([lk_img, xf_img])
                    w_feat = np.concatenate([
                        np.ones(n_lk_matches, dtype=np.float64),
                        np.ones(n_xfeat_matches, dtype=np.float64),
                    ])
                elif n_xfeat_matches > 0:
                    obj_feat, img_feat = xf_obj, xf_img
                    w_feat = np.ones(n_xfeat_matches, dtype=np.float64)
                elif n_lk_matches > 0:
                    obj_feat, img_feat = lk_obj, lk_img
                    w_feat = np.ones(n_lk_matches, dtype=np.float64)

            if len(obj_feat) < 6:
                return False, None, None, 1.0, len(obj_feat), (
                    f"[{xf_label}] Frame {frame_prev}->{frame_next}: Too few consistent features ({len(obj_feat)})."
                )

            cmds.currentTime(frame_next, edit=True)
            K_next = tracker.get_image_plate_intrinsics(camera_transform, img_w, img_h)

            # Initial RANSAC pose (use EPnP cold-start if fast jump or iterative fails)
            rvec_cur, tvec_cur = rvec_prev.copy(), tvec_prev.copy()
            use_epnp_cold = (not lk_healthy) and (median_disp > 15.0)
            ok_pnp, rvec_p, tvec_p, inliers = cv2.solvePnPRansac(
                obj_feat,
                img_feat,
                K_next,
                dist_coeffs,
                rvec=rvec_prev.copy(),
                tvec=tvec_prev.copy(),
                useExtrinsicGuess=not use_epnp_cold,
                iterationsCount=300,
                reprojectionError=2.2 if use_epnp_cold else 1.8,
                confidence=0.995,
                flags=cv2.SOLVEPNP_EPNP if use_epnp_cold else cv2.SOLVEPNP_ITERATIVE,
            )
            if (not ok_pnp or inliers is None or len(inliers) < 6) and not use_epnp_cold:
                ok_pnp, rvec_p, tvec_p, inliers = cv2.solvePnPRansac(
                    obj_feat,
                    img_feat,
                    K_next,
                    dist_coeffs,
                    useExtrinsicGuess=False,
                    iterationsCount=300,
                    reprojectionError=2.5,
                    confidence=0.995,
                    flags=cv2.SOLVEPNP_EPNP,
                )
            if not ok_pnp or inliers is None or len(inliers) < 4:
                return False, None, None, 1.0, 0, f"[{xf_label}] Frame {frame_prev}->{frame_next}: PnP RANSAC failed."

            inl_idx = inliers.flatten()
            obj_feat = obj_feat[inl_idx]
            img_feat = img_feat[inl_idx]
            w_feat = w_feat[inl_idx]
            rvec_cur, tvec_cur = rvec_p, tvec_p
            R_cur, _ = cv2.Rodrigues(rvec_cur)

            # 1D. Coherent-drift gated Keyframe Anchors: ignore random XFeat grid scatter,
            # engage only when systematic coherent drift exceeds threshold or LK is weak/sparse.
            w_anchor = 0.22 if (lk_healthy and n_lk_inliers >= 40) else (0.35 if lk_healthy else 0.60)
            anchor = session.get_best_anchor(R_cur, skip_frame=frame_prev, max_angle_deg=42.0)
            if anchor is not None and len(k1) >= 6:
                proj_a, _ = cv2.projectPoints(anchor["obj_pts"], rvec_cur, tvec_cur, K_next, dist_coeffs)
                proj_a = proj_a.reshape(-1, 2).astype(np.float32)
                ia0, ia1, asims = match_descriptors_mnn(
                    anchor["desc"],
                    d1,
                    min_sim=0.82 if lk_healthy else 0.78,
                    fallback_sim=0.76 if lk_healthy else 0.72,
                    max_spatial_px=12.0 if lk_healthy else 18.0,
                    pts0_pred=proj_a,
                    pts1=k1,
                )
                if len(ia0) >= 6:
                    cand_obj = anchor["obj_pts"][ia0]
                    cand_img = k1[ia1].astype(np.float64)
                    proj_matched = proj_a[ia0]
                    err_a = np.linalg.norm(proj_matched - cand_img, axis=1)
                    keep_a = err_a <= (6.0 if lk_healthy else 8.0)
                    if occ_next is not None:
                        ax = np.clip(np.round(cand_img[:, 0]).astype(np.int32), 0, img_w - 1)
                        ay = np.clip(np.round(cand_img[:, 1]).astype(np.int32), 0, img_h - 1)
                        keep_a &= (occ_next[ay, ax] == 0)
                    if int(np.sum(keep_a)) >= 6:
                        med_a = float(np.median(err_a[keep_a]))
                        keep_a &= (err_a <= max(2.5, 2.0 * med_a))
                    n_keep_a = int(np.sum(keep_a))
                    if n_keep_a >= 8:
                        coherent_drift = float(
                            np.linalg.norm(np.median(cand_img[keep_a] - proj_matched[keep_a], axis=0))
                        )
                        drift_thresh = max(4.5, 0.003 * float(max(img_w, img_h)))
                        inject_anchors = (
                            (not lk_healthy)
                            or (n_lk_inliers < 40 and coherent_drift >= 2.5)
                            or (n_keep_a >= 12 and coherent_drift >= drift_thresh)
                        )
                        if inject_anchors:
                            sel_obj = cand_obj[keep_a]
                            sel_img = cand_img[keep_a]
                            sel_sim = asims[keep_a]
                            if len(sel_obj) > 48:
                                top_idx = np.argpartition(sel_sim, -48)[-48:]
                                sel_obj = sel_obj[top_idx]
                                sel_img = sel_img[top_idx]
                            obj_anch = sel_obj
                            img_anch = sel_img
                            n_anchor_matches = len(obj_anch)
    else:
        cmds.currentTime(frame_next, edit=True)
        K_next = tracker.get_image_plate_intrinsics(camera_transform, img_w, img_h)
        rvec_cur, tvec_cur = rvec_prev.copy(), tvec_prev.copy()
        R_cur = R_prev.copy()

    # ------------------------------------------------------------------
    # Stage 2: Calibrated SRT3D Silhouette / Contour Refinement
    # ------------------------------------------------------------------
    f_scale = 1.0
    n_sil_inliers = 0
    if use_sil:
        static_frame = float(np.mean(np.abs(gray_next.astype(np.float32) - gray_prev.astype(np.float32)))) < 0.25
        if not static_frame:
            grad_x_prev = cv2.Sobel(gray_prev, cv2.CV_32F, 1, 0, ksize=3) * 0.25
            grad_y_prev = cv2.Sobel(gray_prev, cv2.CV_32F, 0, 1, ksize=3) * 0.25
            grad_x = cv2.Sobel(gray_next, cv2.CV_32F, 1, 0, ksize=3) * 0.25
            grad_y = cv2.Sobel(gray_next, cv2.CV_32F, 0, 1, ksize=3) * 0.25

            inward_offset = 2.0
            radii = (24, 12, 6) if engine_mode == "silhouette" else (10,)
            sil_scale = 1.0 if engine_mode == "silhouette" else 0.15

            # Calibrate contour baseline `s_bias` on `frame_prev` to reject internal UI/rounded-corner mismatches
            obj_c0, pts_c0, nrm_c0 = _extract_silhouette_contours(
                mesh_transform,
                camera_transform,
                R_prev,
                tvec_prev,
                K_prev,
                img_w,
                img_h,
                dist_coeffs=dist_coeffs,
                excluded_faces=state.excluded_faces,
                occ_mask_2d=occ_prev_sil,
                mask_is_target=mask_is_target,
                occlusion_meshes=state.occlusion_meshes,
                num_samples=96,
                inward_px=inward_offset,
            )
            cal_obj = np.empty((0, 3), dtype=np.float64)
            cal_nrm0 = np.empty((0, 2), dtype=np.float64)
            cal_sbias = np.empty((0,), dtype=np.float64)
            if len(obj_c0) >= 8:
                valid_p, _tp, _wp, s_prev = _find_contour_correspondences(
                    pts_c0,
                    nrm_c0,
                    bgr_prev,
                    grad_x_prev,
                    grad_y_prev,
                    session.region_model,
                    search_radius_px=radii[0],
                    occ_next=occ_prev_sil,
                    mask_is_target=mask_is_target,
                    return_offsets=True,
                )
                cal_ok = valid_p & (np.abs(s_prev) <= 4.5)
                if int(np.sum(cal_ok)) >= 8:
                    cal_obj = obj_c0[cal_ok]
                    cal_nrm0 = nrm_c0[cal_ok]
                    cal_sbias = s_prev[cal_ok]

            reg_rot = (1.6 if len(cal_obj) < 30 else 0.45) if engine_mode == "silhouette" else 0.25
            reg_z = (0.70 if len(cal_obj) < 30 else 0.22) if engine_mode == "silhouette" else 0.15

            # If silhouette is heavily occluded (<24 clean contour points), assist with LK corners if available
            sil_obj_feat = obj_feat
            sil_img_feat = img_feat
            sil_w_feat = w_feat
            if engine_mode == "silhouette" and 12 <= len(cal_obj) < 24:
                lk_s_obj, lk_s_img = _run_lk_flow_step(
                    mesh_transform, camera_transform, gray_prev, gray_next, K_prev, state, occ_prev, occ_next, dist_coeffs,
                    override_prev_pose=(R_prev, t_prev),
                )
                if len(lk_s_obj) >= 12:
                    sil_obj_feat = lk_s_obj
                    sil_img_feat = lk_s_img
                    sil_w_feat = np.ones(len(lk_s_obj), dtype=np.float64)

            if len(cal_obj) >= 12:
                for iter_idx, L in enumerate(radii):
                    if iter_idx == 0:
                        obj_c = cal_obj
                        pts_c = pts_c0[cal_ok]
                        nrm_c = cal_nrm0
                        sbias_cur = cal_sbias
                    else:
                        R_cur, _ = cv2.Rodrigues(rvec_cur)
                        obj_c, pts_c, nrm_c = _extract_silhouette_contours(
                            mesh_transform,
                            camera_transform,
                            R_cur,
                            tvec_cur,
                            K_next,
                            img_w,
                            img_h,
                            dist_coeffs=dist_coeffs,
                            excluded_faces=state.excluded_faces,
                            occ_mask_2d=occ_next_sil,
                            mask_is_target=mask_is_target,
                            occlusion_meshes=state.occlusion_meshes,
                            num_samples=96,
                            inward_px=inward_offset,
                        )
                        if len(obj_c) < 12:
                            break
                        sbias_cur = np.zeros(len(obj_c), dtype=np.float64)

                    valid_c, edge_target, w_c, _s_next = _find_contour_correspondences(
                        pts_c,
                        nrm_c,
                        bgr_next,
                        grad_x,
                        grad_y,
                        session.region_model,
                        search_radius_px=L,
                        occ_next=occ_next_sil,
                        mask_is_target=mask_is_target,
                        return_offsets=True,
                    )
                    n_valid_c = int(np.sum(valid_c))
                    if n_valid_c < 8:
                        continue

                    n_sil_inliers = n_valid_c
                    target_inward = (
                        edge_target[valid_c]
                        - (sbias_cur[valid_c, None] + inward_offset) * nrm_c[valid_c]
                    )

                    rvec_cur, tvec_cur, f_scale = _refine_pose_joint_lm(
                        K_next,
                        rvec_cur,
                        tvec_cur,
                        rvec_prev,
                        tvec_prev,
                        dist_coeffs=dist_coeffs,
                        obj_feat=sil_obj_feat,
                        img_feat=sil_img_feat,
                        w_feat=sil_w_feat,
                        obj_anchor=obj_anch,
                        img_anchor=img_anch,
                        w_anchor=w_anchor,
                        obj_sil=obj_c[valid_c],
                        target_sil=target_inward,
                        normals_sil=nrm_c[valid_c],
                        w_sil=w_c[valid_c],
                        sil_scale=sil_scale,
                        estimate_focal_step=bool(state.track_focal_length),
                        reg_rot=reg_rot,
                        reg_z=reg_z,
                    )

        # Pure silhouette fallback: if static frame keep pose; if contour starved (<10), try LK rescue
        if engine_mode == "silhouette" and not static_frame and n_sil_inliers < 10:
            lk_obj, lk_img = _run_lk_flow_step(
                mesh_transform, camera_transform, gray_prev, gray_next, K_prev, state, occ_prev, occ_next, dist_coeffs,
                override_prev_pose=(R_prev, t_prev),
            )
            if len(lk_obj) >= 6:
                rvec_cur, tvec_cur, f_scale = _refine_pose_joint_lm(
                    K_next,
                    rvec_cur,
                    tvec_cur,
                    rvec_prev,
                    tvec_prev,
                    dist_coeffs=dist_coeffs,
                    obj_feat=lk_obj,
                    img_feat=lk_img,
                    estimate_focal_step=bool(state.track_focal_length),
                )
                n_sil_inliers = len(lk_obj)
            elif n_sil_inliers == 0:
                return False, None, None, 1.0, 0, f"[SRT3D] Frame {frame_prev}->{frame_next}: Contour signal too weak."
        elif engine_mode == "hybrid_full" and n_sil_inliers == 0 and len(obj_feat) > 0:
            # Hybrid Full still refines features + anchors cleanly even when contour is skipped
            try:
                rvec_cur, tvec_cur, f_scale = _refine_pose_joint_lm(
                    K_next,
                    rvec_cur,
                    tvec_cur,
                    rvec_prev,
                    tvec_prev,
                    dist_coeffs=dist_coeffs,
                    obj_feat=obj_feat,
                    img_feat=img_feat,
                    w_feat=w_feat,
                    obj_anchor=obj_anch,
                    img_anchor=img_anch,
                    w_anchor=w_anchor,
                    estimate_focal_step=bool(state.track_focal_length),
                )
            except Exception:
                pass
    else:
        # Pure `hybrid_xfeat`: single joint LM pass over features + Keyframe Anchors
        try:
            rvec_cur, tvec_cur, f_scale = _refine_pose_joint_lm(
                K_next,
                rvec_cur,
                tvec_cur,
                rvec_prev,
                tvec_prev,
                dist_coeffs=dist_coeffs,
                obj_feat=obj_feat,
                img_feat=img_feat,
                w_feat=w_feat,
                obj_anchor=obj_anch,
                img_anchor=img_anch,
                w_anchor=w_anchor,
                estimate_focal_step=bool(state.track_focal_length),
            )
        except Exception:
            pass

    R_next, _ = cv2.Rodrigues(rvec_cur)
    total_obs = max(1, len(obj_feat) + n_anchor_matches + n_sil_inliers)
    inlier_count = len(obj_feat) + n_anchor_matches + n_sil_inliers
    state.frame_confidence[int(frame_next)] = (int(inlier_count), int(total_obs))

    if engine_mode == "silhouette":
        mask_tag = " +Mask" if mask_is_target else ""
        msg = f"[SRT3D{mask_tag}] Tracked {frame_prev}->{frame_next} ({n_sil_inliers} contour pts)"
    elif engine_mode == "hybrid_full":
        mask_tag = "+Mask" if mask_is_target else ""
        msg = (
            f"[{xf_label}+Sil{mask_tag}] Tracked {frame_prev}->{frame_next} "
            f"({len(obj_feat)} feat + {n_anchor_matches} anch + {n_sil_inliers} sil)"
        )
    else:
        msg = (
            f"[{xf_label}+LK] Tracked {frame_prev}->{frame_next} "
            f"({len(obj_feat)} feat + {n_anchor_matches} anch)"
        )
    return True, R_next, tvec_cur, f_scale, int(inlier_count), msg
