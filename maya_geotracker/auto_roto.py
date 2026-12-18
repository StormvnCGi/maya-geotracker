"""3-Mode Auto-Roto & SynthEyes-style MobileSAM Interactive Object Selection Engine."""

from collections import OrderedDict
import hashlib
import os
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import cv2
import maya.cmds as cmds

import maya_geotracker.state as state_mod
from maya_geotracker import mesh_presets, tracker


_HUMANSEG_NET_CACHE = None
_U2NETP_NET_CACHE = None
_SAM_ENGINE_CACHE = None

ROTO_MODES = [
    ("Hands / Skin (Fast)", "hands"),
    ("AI Person (PP-HumanSeg)", "ai_person"),
    ("AI Foreground Object (U2-Net)", "ai_object"),
    ("Green Screen (Chroma)", "green_screen"),
    ("Blue Screen (Chroma)", "blue_screen"),
]


def _get_humanseg_net():
    global _HUMANSEG_NET_CACHE
    if _HUMANSEG_NET_CACHE is not None:
        return _HUMANSEG_NET_CACHE
    path = getattr(mesh_presets, "PPHUMANSEG_ONNX", "")
    if not path or not os.path.isfile(path):
        return None
    _HUMANSEG_NET_CACHE = cv2.dnn.readNetFromONNX(path)
    return _HUMANSEG_NET_CACHE


def _get_u2netp_net():
    global _U2NETP_NET_CACHE
    if _U2NETP_NET_CACHE is not None:
        return _U2NETP_NET_CACHE
    path = getattr(mesh_presets, "U2NETP_ONNX", "")
    if not path or not os.path.isfile(path):
        return None
    _U2NETP_NET_CACHE = cv2.dnn.readNetFromONNX(path)
    return _U2NETP_NET_CACHE


def _apply_morph_and_dilate(mask_u8: np.ndarray, dilate_px: int, open_k: int = 5) -> np.ndarray:
    if np.any(mask_u8 > 127):
        if open_k >= 3:
            k_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
            mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k_clean)
            mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k_clean)
    if dilate_px > 0 and np.any(mask_u8 > 127):
        k_sz = max(3, int(dilate_px) * 2 + 1)
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        mask_u8 = cv2.dilate(mask_u8, k_dil)
    return np.where(mask_u8 > 127, 255, 0).astype(np.uint8)


def _dilate_only(mask_u8: np.ndarray, dilate_px: int) -> np.ndarray:
    if dilate_px > 0 and np.any(mask_u8 > 127):
        k_sz = max(3, int(dilate_px) * 2 + 1)
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        mask_u8 = cv2.dilate(mask_u8, k_dil)
    return np.where(mask_u8 > 127, 255, 0).astype(np.uint8)


def is_sam_available() -> Tuple[bool, str]:
    """Return whether ONNX Runtime + MobileSAM ONNX weights are available."""
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        return False, "onnxruntime not installed (re-run drag_drop_install.py to enable AI Smart Select)."

    enc_p = getattr(mesh_presets, "MOBILESAM_ENCODER_ONNX", "")
    dec_p = getattr(mesh_presets, "MOBILESAM_DECODER_ONNX", "")
    if not enc_p or not os.path.isfile(enc_p) or not dec_p or not os.path.isfile(dec_p):
        return False, "Missing MobileSAM ONNX weights in assets/."
    return True, "MobileSAM AI Ready"


class MobileSAMEngine:
    """Lazy-loaded MobileSAM ONNX engine with LRU frame-embedding cache (~25 ms interactive decode)."""

    def __init__(self, enc_path: str, dec_path: str, max_cache: int = 8):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(8, max(2, os.cpu_count() or 4))
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._enc = ort.InferenceSession(enc_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self._dec = ort.InferenceSession(dec_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self._enc_input_name = self._enc.get_inputs()[0].name
        self._emb_cache: OrderedDict = OrderedDict()
        self._max_cache = int(max_cache)

    @staticmethod
    def _make_key(bgr_img: np.ndarray, cache_key: Optional[str]) -> Tuple[str, int, int]:
        h, w = bgr_img.shape[:2]
        if cache_key:
            return (str(cache_key), h, w)
        thumb = cv2.resize(bgr_img, (24, 24), interpolation=cv2.INTER_AREA)
        digest = hashlib.md5(thumb.tobytes()).hexdigest()
        return (digest, h, w)

    def get_embedding(self, bgr_img: np.ndarray, cache_key: Optional[str] = None) -> np.ndarray:
        key = self._make_key(bgr_img, cache_key)
        if key in self._emb_cache:
            emb = self._emb_cache.pop(key)
            self._emb_cache[key] = emb
            return emb

        # Acly/MobileSAM encoder pads to 1024x1024 internally without resizing, so scale longest side to 1024 first
        h, w = bgr_img.shape[:2]
        sc = 1024.0 / float(max(1, h, w))
        rw = max(1, int(round(w * sc)))
        rh = max(1, int(round(h * sc)))
        resized = cv2.resize(bgr_img, (rw, rh), interpolation=cv2.INTER_LINEAR) if (rw, rh) != (w, h) else bgr_img
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        emb = self._enc.run(None, {self._enc_input_name: rgb})[0]
        self._emb_cache[key] = emb
        while len(self._emb_cache) > self._max_cache:
            self._emb_cache.popitem(last=False)
        return emb

    def _run_decoder_candidates(
        self,
        bgr_img: np.ndarray,
        points_xy: Sequence[Tuple[float, float]],
        point_labels: Sequence[int],
        box_xyxy: Optional[Tuple[float, float, float, float]] = None,
        cache_key: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        h, w = bgr_img.shape[:2]
        sc = 1024.0 / float(max(1, h, w))

        coords_list: List[List[float]] = []
        labels_list: List[float] = []

        if box_xyxy is not None:
            bx0, by0, bx1, by1 = [float(v) for v in box_xyxy]
            x0, x1 = min(bx0, bx1), max(bx0, bx1)
            y0, y1 = min(by0, by1), max(by0, by1)
            coords_list.append([x0 * sc, y0 * sc])
            coords_list.append([x1 * sc, y1 * sc])
            labels_list.extend([2.0, 3.0])

        for (px, py), lbl in zip(points_xy, point_labels):
            coords_list.append([float(px) * sc, float(py) * sc])
            labels_list.append(1.0 if int(lbl) > 0 else 0.0)

        if box_xyxy is None:
            # Official SAM ONNX decoder requires trailing padding point label=-1 when no box is provided
            coords_list.append([0.0, 0.0])
            labels_list.append(-1.0)

        emb = self.get_embedding(bgr_img, cache_key=cache_key)
        pt_coords = np.asarray(coords_list, dtype=np.float32)[None, :, :]
        pt_labels = np.asarray(labels_list, dtype=np.float32)[None, :]

        masks, ious, _ = self._dec.run(
            None,
            {
                "image_embeddings": emb,
                "point_coords": pt_coords,
                "point_labels": pt_labels,
                "mask_input": np.zeros((1, 1, 256, 256), dtype=np.float32),
                "has_mask_input": np.array([0.0], dtype=np.float32),
                "orig_im_size": np.array([float(h), float(w)], dtype=np.float32),
            },
        )
        return masks, ious

    def predict_mask_with_raw(
        self,
        bgr_img: np.ndarray,
        points_xy: Sequence[Tuple[float, float]],
        point_labels: Sequence[int],
        box_xyxy: Optional[Tuple[float, float, float, float]] = None,
        dilate_px: int = 0,
        cache_key: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (dilated_mask_u8, raw_undilated_mask_u8)."""
        masks, ious = self._run_decoder_candidates(
            bgr_img, points_xy, point_labels, box_xyxy=box_xyxy, cache_key=cache_key
        )
        # Single positive point without box uses SAM multi-mask disambiguation (indices 1..3); otherwise index 0
        if len(points_xy) == 1 and int(point_labels[0]) == 1 and box_xyxy is None and masks.shape[1] >= 4:
            best_idx = 1 + int(np.argmax(ious[0, 1:4]))
        else:
            best_idx = 0

        raw_u8 = np.where(masks[0, best_idx] > 0.0, 255, 0).astype(np.uint8)
        if np.any(raw_u8 > 127):
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            raw_u8 = cv2.morphologyEx(raw_u8, cv2.MORPH_CLOSE, k3)
        return _dilate_only(raw_u8, dilate_px=dilate_px), raw_u8

    def predict_mask(
        self,
        bgr_img: np.ndarray,
        points_xy: Sequence[Tuple[float, float]],
        point_labels: Sequence[int],
        box_xyxy: Optional[Tuple[float, float, float, float]] = None,
        dilate_px: int = 0,
        cache_key: Optional[str] = None,
    ) -> np.ndarray:
        dilated, _raw = self.predict_mask_with_raw(
            bgr_img, points_xy, point_labels, box_xyxy=box_xyxy, dilate_px=dilate_px, cache_key=cache_key
        )
        return dilated

    def predict_best_tracked_mask(
        self,
        bgr_img: np.ndarray,
        warped_mask_u8: np.ndarray,
        points_xy: Sequence[Tuple[float, float]],
        point_labels: Sequence[int],
        box_xyxy: Optional[Tuple[float, float, float, float]] = None,
        cache_key: Optional[str] = None,
    ) -> Tuple[Optional[np.ndarray], float]:
        """Evaluate all 4 SAM candidate masks against `warped_mask_u8` and return (best_raw_mask, iou)."""
        masks, _ious = self._run_decoder_candidates(
            bgr_img, points_xy, point_labels, box_xyxy=box_xyxy, cache_key=cache_key
        )
        ref = warped_mask_u8 > 127
        ref_area = int(np.count_nonzero(ref))
        if ref_area == 0:
            return None, 0.0

        h, w = ref.shape[:2]
        total_px = float(h * w)
        ref_frac = float(ref_area) / max(1.0, total_px)
        neg_pts = [
            (int(round(px)), int(round(py)))
            for (px, py), lbl in zip(points_xy, point_labels)
            if int(lbl) == 0 and 0 <= int(round(px)) < w and 0 <= int(round(py)) < h
        ]
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

        best_mask: Optional[np.ndarray] = None
        best_score = -1.0
        best_iou = 0.0

        for idx in range(masks.shape[1]):
            cand = masks[0, idx] > 0.0
            if cand.shape != ref.shape:
                cand = cv2.resize(
                    cand.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST
                ) > 127
            cand_area = int(np.count_nonzero(cand))
            if cand_area == 0:
                continue
            cand_frac = float(cand_area) / max(1.0, total_px)
            if ref_frac < 0.72 and cand_frac > 0.90:
                continue

            inter = int(np.count_nonzero(cand & ref))
            union = ref_area + cand_area - inter
            iou = float(inter) / float(max(1, union))

            neg_hits = sum(1 for nx, ny in neg_pts if cand[ny, nx])
            score = iou - 0.15 * float(neg_hits)
            if score > best_score:
                best_score = score
                best_iou = iou
                raw_u8 = np.where(cand, 255, 0).astype(np.uint8)
                best_mask = cv2.morphologyEx(raw_u8, cv2.MORPH_CLOSE, k3)

        return best_mask, best_iou


def _get_sam_engine() -> Optional[MobileSAMEngine]:
    global _SAM_ENGINE_CACHE
    if _SAM_ENGINE_CACHE is not None:
        return _SAM_ENGINE_CACHE
    ok, _ = is_sam_available()
    if not ok:
        return None
    try:
        _SAM_ENGINE_CACHE = MobileSAMEngine(
            mesh_presets.MOBILESAM_ENCODER_ONNX,
            mesh_presets.MOBILESAM_DECODER_ONNX,
        )
        return _SAM_ENGINE_CACHE
    except Exception:
        return None


def roto_hands_skin(bgr_img: np.ndarray, dilate_px: int = 8) -> np.ndarray:
    """Fast YCrCb + HSV hand, finger, and painted-nail segmentation."""
    ycrcb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)

    skin = (
        (ycrcb[:, :, 1] >= 131)
        & (ycrcb[:, :, 1] <= 190)
        & (ycrcb[:, :, 2] >= 70)
        & (ycrcb[:, :, 2] <= 135)
        & (hsv[:, :, 1] >= 28)
        & (hsv[:, :, 2] >= 40)
    )
    nails = (
        ((hsv[:, :, 0] <= 16) | (hsv[:, :, 0] >= 162))
        & (hsv[:, :, 1] >= 45)
        & (hsv[:, :, 2] >= 20)
    )
    mask = ((skin | nails).astype(np.uint8)) * 255
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    return _apply_morph_and_dilate(mask, dilate_px=dilate_px)


def roto_ai_person(bgr_img: np.ndarray, dilate_px: int = 4) -> Optional[np.ndarray]:
    """AI human/person/hand segmentation via PP-HumanSeg ONNX."""
    net = _get_humanseg_net()
    if net is None:
        return None

    h, w = bgr_img.shape[:2]
    rgb = cv2.cvtColor(cv2.resize(bgr_img, (192, 192), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    inp = (rgb.astype(np.float32) / 255.0 - 0.5) / 0.5
    blob = np.transpose(inp, (2, 0, 1))[None, ...]

    net.setInput(blob)
    out = net.forward(net.getUnconnectedOutLayersNames())[0]
    if out.ndim == 4 and out.shape[1] >= 2:
        c0 = out[0, 0]
        c1 = out[0, 1]
        # PP-HumanSeg ONNX outputs probabilities in [0, 1]; apply softmax only if raw logits
        if float(c1.min()) < -0.05 or float(c1.max()) > 1.05:
            m = np.maximum(c0, c1)
            e0 = np.exp(c0 - m)
            e1 = np.exp(c1 - m)
            prob_fg = e1 / np.maximum(e0 + e1, 1e-8)
        else:
            prob_fg = c1
    else:
        prob_fg = np.squeeze(out)

    prob_full = cv2.resize(prob_fg.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    mask = np.where(prob_full >= 0.50, 255, 0).astype(np.uint8)
    return _apply_morph_and_dilate(mask, dilate_px=dilate_px)


def roto_ai_object(bgr_img: np.ndarray, dilate_px: int = 4) -> Optional[np.ndarray]:
    """AI salient foreground object segmentation via U2-Net-P ONNX."""
    net = _get_u2netp_net()
    if net is None:
        return None

    h, w = bgr_img.shape[:2]
    rgb = cv2.cvtColor(cv2.resize(bgr_img, (320, 320), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = (rgb.astype(np.float32) / 255.0 - mean) / std
    blob = np.transpose(inp, (2, 0, 1))[None, ...]

    net.setInput(blob)
    out = net.forward(net.getUnconnectedOutLayersNames())[0]
    pred = np.squeeze(out).astype(np.float32)
    if float(pred.min()) < -0.1 or float(pred.max()) > 1.1:
        pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -30.0, 30.0)))
    pmin, pmax = float(pred.min()), float(pred.max())
    if pmax - pmin > 1e-4:
        pred = (pred - pmin) / (pmax - pmin)

    prob_full = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = np.where(prob_full >= 0.45, 255, 0).astype(np.uint8)
    return _apply_morph_and_dilate(mask, dilate_px=dilate_px)


def roto_chroma_screen(
    bgr_img: np.ndarray,
    screen: str = "green",
    dilate_px: int = 2,
) -> np.ndarray:
    """Fast HSV + color-dominance chroma backdrop mask (255 = green/blue backdrop ignored, absorbs + markers)."""
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    b_ch, g_ch, r_ch = cv2.split(bgr_img)
    b16 = b_ch.astype(np.int16)
    g16 = g_ch.astype(np.int16)
    r16 = r_ch.astype(np.int16)

    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    if screen == "blue":
        chroma = (
            (h_ch >= 92)
            & (h_ch <= 135)
            & (s_ch >= 42)
            & (v_ch >= 35)
            & ((b16 - np.maximum(r16, g16)) >= 14)
        )
    else:
        chroma = (
            (h_ch >= 34)
            & (h_ch <= 92)
            & (s_ch >= 38)
            & (v_ch >= 35)
            & ((g16 - np.maximum(r16, b16)) >= 14)
        )

    mask = chroma.astype(np.uint8) * 255
    # Close small dark tracking markers (+ signs) and creases inside the backdrop
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    return _apply_morph_and_dilate(mask, dilate_px=dilate_px, open_k=3)


def roto_frame(mode: str, bgr_img: np.ndarray, dilate_px: int = 6) -> Tuple[bool, Optional[np.ndarray], str]:
    """Run selected Auto-Roto mode on a single BGR frame."""
    if bgr_img is None or bgr_img.size == 0:
        return False, None, "Empty image frame."

    if mode == "hands":
        m = roto_hands_skin(bgr_img, dilate_px=max(dilate_px, 6))
        return True, m, "Hands / Skin Auto-Roto complete."
    if mode == "ai_person":
        m = roto_ai_person(bgr_img, dilate_px=max(0, min(dilate_px, 6)))
        if m is None:
            return False, None, "Missing PP-HumanSeg model (assets/human_segmentation_pphumanseg_2023mar.onnx)."
        return True, m, "AI Person Auto-Roto complete."
    if mode == "ai_object":
        m = roto_ai_object(bgr_img, dilate_px=max(0, min(dilate_px, 6)))
        if m is None:
            return False, None, "Missing U2-Net-P model (assets/u2netp.onnx)."
        return True, m, "AI Object Auto-Roto complete."
    if mode == "green_screen":
        m = roto_chroma_screen(bgr_img, screen="green", dilate_px=max(0, min(dilate_px, 4)))
        return True, m, "Green Screen (Chroma) Auto-Roto complete."
    if mode == "blue_screen":
        m = roto_chroma_screen(bgr_img, screen="blue", dilate_px=max(0, min(dilate_px, 4)))
        return True, m, "Blue Screen (Chroma) Auto-Roto complete."
    return False, None, f"Unknown Auto-Roto mode '{mode}'."


def smart_snap_from_brush(
    bgr_img: np.ndarray,
    brush_mask_u8: np.ndarray,
    max_dim: int = 640,
    iters: int = 4,
) -> np.ndarray:
    """Snap rough user brush strokes cleanly to object edges using GrabCut inside padded ROI."""
    h, w = bgr_img.shape[:2]
    ys, xs = np.nonzero(brush_mask_u8 > 127)
    if len(xs) == 0:
        return np.zeros((h, w), dtype=np.uint8)

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
    margin = max(48, int(round(0.35 * max(bw, bh))))

    rx0 = max(0, x0 - margin)
    ry0 = max(0, y0 - margin)
    rx1 = min(w, x1 + 1 + margin)
    ry1 = min(h, y1 + 1 + margin)

    roi_bgr = bgr_img[ry0:ry1, rx0:rx1]
    roi_brush = np.where(brush_mask_u8[ry0:ry1, rx0:rx1] > 127, 255, 0).astype(np.uint8)
    rh, rw = roi_bgr.shape[:2]

    sc = min(1.0, float(max_dim) / float(max(1, rw, rh)))
    if sc < 1.0:
        sw = max(32, int(round(rw * sc)))
        sh = max(32, int(round(rh * sc)))
        s_bgr = cv2.resize(roi_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        s_brush = cv2.resize(roi_brush, (sw, sh), interpolation=cv2.INTER_NEAREST)
    else:
        sw, sh = rw, rh
        s_bgr = roi_bgr
        s_brush = roi_brush

    # Initialize GrabCut seeds: definite FG = brush, probable FG = halo, probable BG = middle, definite BG = outer rim
    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    pad_x = max(2, int(round(0.08 * sw)))
    pad_y = max(2, int(round(0.08 * sh)))
    gc_mask[:pad_y, :] = cv2.GC_BGD
    gc_mask[sh - pad_y :, :] = cv2.GC_BGD
    gc_mask[:, :pad_x] = cv2.GC_BGD
    gc_mask[:, sw - pad_x :] = cv2.GC_BGD

    halo_r = max(5, int(round(22 * sc)))
    k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (halo_r * 2 + 1, halo_r * 2 + 1))
    halo = cv2.dilate(s_brush, k_halo) > 127
    gc_mask[halo] = cv2.GC_PR_FGD
    gc_mask[s_brush > 127] = cv2.GC_FGD

    # Ensure both BG & FG pixels exist before calling GrabCut
    if not np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)):
        return brush_mask_u8.copy()

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(s_bgr, gc_mask, None, bgd_model, fgd_model, int(iters), cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return brush_mask_u8.copy()

    res_s = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    res_s = cv2.morphologyEx(res_s, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if (sw, sh) != (rw, rh):
        res_roi = cv2.resize(res_s, (rw, rh), interpolation=cv2.INTER_LINEAR)
        res_roi = np.where(res_roi > 127, 255, 0).astype(np.uint8)
    else:
        res_roi = res_s

    out_full = np.zeros((h, w), dtype=np.uint8)
    out_full[ry0:ry1, rx0:rx1] = res_roi
    return out_full


def _refine_warped_mask_grabcut(
    bgr_img: np.ndarray, warped_mask_u8: np.ndarray, max_dim: int = 480
) -> np.ndarray:
    """Fast 2-iteration GrabCut edge-lock around an optical-flow warped mask."""
    if not np.any(warped_mask_u8 > 127):
        return warped_mask_u8

    h, w = bgr_img.shape[:2]
    ys, xs = np.nonzero(warped_mask_u8 > 127)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
    margin = max(24, int(round(0.22 * max(bw, bh))))

    rx0 = max(0, x0 - margin)
    ry0 = max(0, y0 - margin)
    rx1 = min(w, x1 + 1 + margin)
    ry1 = min(h, y1 + 1 + margin)

    roi_bgr = bgr_img[ry0:ry1, rx0:rx1]
    roi_m = np.where(warped_mask_u8[ry0:ry1, rx0:rx1] > 127, 255, 0).astype(np.uint8)
    rh, rw = roi_bgr.shape[:2]

    sc = min(1.0, float(max_dim) / float(max(1, rw, rh)))
    sw, sh = max(24, int(round(rw * sc))), max(24, int(round(rh * sc)))
    s_bgr = cv2.resize(roi_bgr, (sw, sh), interpolation=cv2.INTER_AREA) if sc < 1.0 else roi_bgr
    s_m = cv2.resize(roi_m, (sw, sh), interpolation=cv2.INTER_NEAREST) if sc < 1.0 else roi_m

    k_core = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    core = cv2.erode(s_m, k_core) > 127
    if not np.any(core):
        return warped_mask_u8
    outer = cv2.dilate(s_m, k_outer) > 127

    gc_mask = np.full((sh, sw), cv2.GC_BGD, dtype=np.uint8)
    gc_mask[outer] = cv2.GC_PR_BGD
    gc_mask[s_m > 127] = cv2.GC_PR_FGD
    gc_mask[core] = cv2.GC_FGD
    if not np.any(gc_mask == cv2.GC_BGD):
        return warped_mask_u8

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(s_bgr, gc_mask, None, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return warped_mask_u8

    res_s = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    if (sw, sh) != (rw, rh):
        res_roi = cv2.resize(res_s, (rw, rh), interpolation=cv2.INTER_LINEAR)
        res_roi = np.where(res_roi > 127, 255, 0).astype(np.uint8)
    else:
        res_roi = res_s

    out_full = np.zeros((h, w), dtype=np.uint8)
    out_full[ry0:ry1, rx0:rx1] = res_roi
    return out_full


def _finalize_mask_sequence_to_state(first_path: str, status_msg: str) -> None:
    state = state_mod.GeoTrackerState.instance()
    if first_path and os.path.isfile(first_path):
        state.mask_2d_path = first_path
    state.mask_2d_sequence_mode = True
    state.mask_2d_invert = False
    state.last_status = status_msg
    state.save_to_scene()
    state.notify()


def run_auto_roto_range(
    mode: str,
    start_frame: int,
    end_frame: int,
    mask_dir: str,
    dilate_px: int = 6,
    feather_px: int = 0,
    apply_to_state: bool = True,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
    frame_cb: Optional[Callable[[int, np.ndarray, np.ndarray], None]] = None,
) -> Tuple[bool, int, str]:
    """Generate per-frame Auto-Roto masks across `start_frame..end_frame`."""
    from maya_geotracker import mask_painter

    state = state_mod.GeoTrackerState.instance()
    cam = state.camera_transform
    img_plane = tracker.get_camera_image_plane(cam) if cam else None
    if not img_plane:
        return False, 0, "No Image Plane found on active camera."

    f0, f1 = min(int(start_frame), int(end_frame)), max(int(start_frame), int(end_frame))
    frames = list(range(f0, f1 + 1))
    total = len(frames)
    saved = 0
    first_path = ""

    os.makedirs(mask_dir, exist_ok=True)
    for idx, f_num in enumerate(frames):
        if cancel_cb and cancel_cb():
            break
        img_path = tracker.resolve_image_path_for_frame(img_plane, f_num)
        if not img_path or not os.path.isfile(img_path):
            continue
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            continue

        ok, mask_u8, err_m = roto_frame(mode, bgr, dilate_px=dilate_px)
        if not ok or mask_u8 is None:
            return False, saved, err_m

        out_p = mask_painter.get_mask_file_path(mask_dir, f_num, per_frame=True)
        if mask_painter.save_painted_mask(mask_u8, out_p, feather_px=feather_px):
            saved += 1
            if not first_path:
                first_path = out_p

        if frame_cb:
            disp_m = mask_painter.apply_mask_feather(mask_u8, feather_px=feather_px) if feather_px > 0 else mask_u8
            frame_cb(f_num, bgr, disp_m)
        if progress_cb:
            progress_cb(idx + 1, total, f"Auto-Roto ({mode}) F{f_num} [{idx + 1}/{total}]")

    if saved == 0:
        return False, 0, "No frames could be processed for Auto-Roto."

    msg = f"Auto-Roto ({mode}): generated {saved} mask frame(s) (F{f0}..F{f1})."
    if apply_to_state:
        _finalize_mask_sequence_to_state(first_path, msg)
    return True, saved, msg


def _grabcut_from_prompts(
    bgr_img: np.ndarray,
    points_xy: Sequence[Tuple[float, float]],
    point_labels: Sequence[int],
    box_xyxy: Optional[Tuple[float, float, float, float]] = None,
    dilate_px: int = 0,
    max_dim: int = 640,
) -> np.ndarray:
    """GrabCut fallback for click/box Smart Select when ONNX Runtime is unavailable."""
    h, w = bgr_img.shape[:2]
    sc = min(1.0, float(max_dim) / float(max(1, w, h)))
    sw = max(32, int(round(w * sc))) if sc < 1.0 else w
    sh = max(32, int(round(h * sc))) if sc < 1.0 else h
    s_bgr = cv2.resize(bgr_img, (sw, sh), interpolation=cv2.INTER_AREA) if sc < 1.0 else bgr_img

    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    rect_mode = False
    gc_rect = (0, 0, sw, sh)

    if box_xyxy is not None:
        bx0, by0, bx1, by1 = [float(v) for v in box_xyxy]
        x0 = max(0, min(sw - 2, int(round(min(bx0, bx1) * sc))))
        y0 = max(0, min(sh - 2, int(round(min(by0, by1) * sc))))
        x1 = max(x0 + 2, min(sw, int(round(max(bx0, bx1) * sc))))
        y1 = max(y0 + 2, min(sh, int(round(max(by0, by1) * sc))))
        gc_mask[:, :] = cv2.GC_BGD
        gc_mask[y0:y1, x0:x1] = cv2.GC_PR_FGD
        if not points_xy:
            rect_mode = True
            gc_rect = (x0, y0, x1 - x0, y1 - y0)

    has_fg = False
    has_bg = bool(box_xyxy is not None)
    r_fg = max(4, int(round(12 * sc)))
    r_bg = max(4, int(round(10 * sc)))
    for (px, py), lbl in zip(points_xy, point_labels):
        sx = int(np.clip(round(float(px) * sc), 0, sw - 1))
        sy = int(np.clip(round(float(py) * sc), 0, sh - 1))
        if int(lbl) > 0:
            if box_xyxy is None:
                cv2.circle(gc_mask, (sx, sy), r_fg * 4, int(cv2.GC_PR_FGD), -1)
            cv2.circle(gc_mask, (sx, sy), r_fg, int(cv2.GC_FGD), -1)
            has_fg = True
        else:
            cv2.circle(gc_mask, (sx, sy), r_bg, int(cv2.GC_BGD), -1)
            has_bg = True

    if not has_bg:
        pad = max(2, int(round(0.03 * min(sw, sh))))
        gc_mask[:pad, :] = cv2.GC_BGD
        gc_mask[sh - pad :, :] = cv2.GC_BGD
        gc_mask[:, :pad] = cv2.GC_BGD
        gc_mask[:, sw - pad :] = cv2.GC_BGD

    if not has_fg and not rect_mode:
        return np.zeros((h, w), dtype=np.uint8)

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    try:
        init_flag = cv2.GC_INIT_WITH_RECT if rect_mode else cv2.GC_INIT_WITH_MASK
        cv2.grabCut(s_bgr, gc_mask, gc_rect, bgd_model, fgd_model, 4, init_flag)
    except cv2.error:
        return np.zeros((h, w), dtype=np.uint8)

    res_s = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    if (sw, sh) != (w, h):
        res_full = cv2.resize(res_s, (w, h), interpolation=cv2.INTER_LINEAR)
        res_full = np.where(res_full > 127, 255, 0).astype(np.uint8)
    else:
        res_full = res_s
    return _apply_morph_and_dilate(res_full, dilate_px=dilate_px, open_k=3)


def smart_select_object(
    bgr_img: np.ndarray,
    points_xy: Sequence[Tuple[float, float]],
    point_labels: Sequence[int],
    box_xyxy: Optional[Tuple[float, float, float, float]] = None,
    dilate_px: int = 0,
    cache_key: Optional[str] = None,
    return_raw: bool = False,
):
    """SynthEyes-style interactive object segmentation via MobileSAM (or GrabCut fallback)."""
    if bgr_img is None or bgr_img.size == 0:
        empty = np.zeros((1, 1), dtype=np.uint8)
        return (False, empty, empty, "Empty image frame.") if return_raw else (False, empty, "Empty image frame.")
    h, w = bgr_img.shape[:2]
    if not points_xy and box_xyxy is None:
        empty = np.zeros((h, w), dtype=np.uint8)
        return (True, empty, empty.copy(), "Cleared active selection.") if return_raw else (True, empty, "Cleared active selection.")

    engine = _get_sam_engine()
    if engine is not None:
        mask_u8, raw_u8 = engine.predict_mask_with_raw(
            bgr_img,
            points_xy=points_xy,
            point_labels=point_labels,
            box_xyxy=box_xyxy,
            dilate_px=dilate_px,
            cache_key=cache_key,
        )
        return (True, mask_u8, raw_u8, "Smart Select (MobileSAM AI)") if return_raw else (True, mask_u8, "Smart Select (MobileSAM AI)")

    raw_u8 = _grabcut_from_prompts(
        bgr_img,
        points_xy=points_xy,
        point_labels=point_labels,
        box_xyxy=box_xyxy,
        dilate_px=0,
    )
    mask_u8 = _dilate_only(raw_u8, dilate_px=dilate_px)
    return (True, mask_u8, raw_u8, "Smart Select (GrabCut fallback)") if return_raw else (True, mask_u8, "Smart Select (GrabCut fallback)")


def _derive_sam_prompts_from_mask(
    warped_mask_u8: np.ndarray,
    tracked_pts: List[Tuple[float, float]],
    tracked_lbls: List[int],
) -> Tuple[List[Tuple[float, float]], List[int], Optional[Tuple[float, float, float, float]]]:
    """Build tight bbox, eroded interior '+' seeds, and exterior ring '-' anchors to stop SAM overflow."""
    h, w = warped_mask_u8.shape[:2]
    bin_m = (warped_mask_u8 > 127).astype(np.uint8)
    ys, xs = np.nonzero(bin_m)
    if len(xs) == 0:
        return [], [], None

    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    pad = max(10.0, 0.08 * max(bw, bh))
    box = (
        max(0.0, x0 - pad),
        max(0.0, y0 - pad),
        min(float(w - 1), x1 + pad),
        min(float(h - 1), y1 + pad),
    )

    # Only keep tracked positive points that remain deep inside the eroded core
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    eroded = cv2.erode(bin_m, k_er)
    core_m = eroded if np.count_nonzero(eroded) >= 16 else bin_m

    pts_out: List[Tuple[float, float]] = []
    lbls_out: List[int] = []
    pos_count = 0
    neg_count = 0
    for (px, py), lbl in zip(tracked_pts, tracked_lbls):
        ix, iy = int(round(px)), int(round(py))
        if 0 <= ix < w and 0 <= iy < h:
            if int(lbl) == 1:
                if core_m[iy, ix] > 0:
                    pts_out.append((float(px), float(py)))
                    lbls_out.append(1)
                    pos_count += 1
            elif bin_m[iy, ix] == 0:
                pts_out.append((float(px), float(py)))
                lbls_out.append(0)
                neg_count += 1

    # Add up to 2 distance-transform interior peaks when tracked + points are sparse
    if pos_count < 2:
        dist = cv2.distanceTransform(bin_m, cv2.DIST_L2, 5).astype(np.float32)
        needed = 2 - pos_count
        suppress_r = max(16, int(round(0.15 * min(bw, bh))))
        for _ in range(needed):
            max_idx = int(np.argmax(dist))
            py_peak, px_peak = divmod(max_idx, w)
            if dist[py_peak, px_peak] <= 0.0:
                break
            pts_out.append((float(px_peak), float(py_peak)))
            lbls_out.append(1)
            pos_count += 1
            cv2.circle(dist, (px_peak, py_peak), suppress_r, 0.0, -1)

    # Sample up to 6 exterior background anchors around 16..42 px outside the warped mask
    k_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))
    k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (85, 85))
    ring = (cv2.dilate(bin_m, k_outer) > 0) & (cv2.dilate(bin_m, k_inner) == 0)
    rys, rxs = np.nonzero(ring)
    if len(rxs) > 0 and neg_count < 8:
        max_auto_neg = min(6, 8 - neg_count)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        angles = np.arctan2(rys.astype(np.float32) - cy, rxs.astype(np.float32) - cx)
        for sector in range(max_auto_neg):
            a0 = -np.pi + (2.0 * np.pi * sector) / max_auto_neg
            a1 = -np.pi + (2.0 * np.pi * (sector + 1)) / max_auto_neg
            in_sec = (angles >= a0) & (angles < a1)
            if np.any(in_sec):
                sx = float(np.median(rxs[in_sec]))
                sy = float(np.median(rys[in_sec]))
                pts_out.append((sx, sy))
                lbls_out.append(0)

    return pts_out, lbls_out, box


def _track_points_fb_lk(
    prev_gray: np.ndarray,
    gray: np.ndarray,
    cur_pts: Sequence[Tuple[float, float]],
    cur_lbls: Sequence[int],
    max_fb_err: float = 2.5,
) -> Tuple[List[Tuple[float, float]], List[int]]:
    """Forward-backward LK point tracking keeping only reliable points within image bounds."""
    if not cur_pts:
        return [], []
    gh, gw = gray.shape[:2]
    p0 = np.asarray(cur_pts, dtype=np.float32).reshape(-1, 1, 2)
    p1, st_f, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=3)
    if p1 is None or st_f is None:
        return [], []
    p0_back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, winSize=(21, 21), maxLevel=3)
    if p0_back is None or st_b is None:
        return [], []

    next_pts: List[Tuple[float, float]] = []
    next_lbls: List[int] = []
    for orig, nxt, bck, sf_i, sb_i, lbl in zip(
        p0.reshape(-1, 2),
        p1.reshape(-1, 2),
        p0_back.reshape(-1, 2),
        st_f.reshape(-1),
        st_b.reshape(-1),
        cur_lbls,
    ):
        if sf_i == 1 and sb_i == 1:
            fb_err = float(np.hypot(orig[0] - bck[0], orig[1] - bck[1]))
            if fb_err <= max_fb_err and 0.0 <= nxt[0] < gw and 0.0 <= nxt[1] < gh:
                next_pts.append((float(nxt[0]), float(nxt[1])))
                next_lbls.append(int(lbl))
    return next_pts, next_lbls


def _extract_raw_core_from_mask(mask_u8: Optional[np.ndarray], dilate_px: int = 0) -> np.ndarray:
    """Keep tracking core un-dilated so `dilate_px` never compounds across frames."""
    if mask_u8 is None or mask_u8.size == 0 or not np.any(mask_u8 > 127):
        return np.zeros((1, 1), dtype=np.uint8) if (mask_u8 is None or mask_u8.size == 0) else np.zeros(mask_u8.shape[:2], dtype=np.uint8)
    if dilate_px > 0:
        r_er = min(int(dilate_px), 6)
        k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_er * 2 + 1, r_er * 2 + 1))
        eroded = cv2.erode(mask_u8, k_er)
        orig_area = max(1, int(np.count_nonzero(mask_u8 > 127)))
        if int(np.count_nonzero(eroded > 127)) >= int(0.40 * orig_area):
            return np.where(eroded > 127, 255, 0).astype(np.uint8)
    return np.where(mask_u8 > 127, 255, 0).astype(np.uint8)


def _track_one_step(
    prev_gray: np.ndarray,
    gray: np.ndarray,
    bgr: np.ndarray,
    img_p: str,
    cur_raw_mask: np.ndarray,
    seed_raw_area: int,
    sam_engine,
    cur_pts: Sequence[Tuple[float, float]] = (),
    cur_lbls: Sequence[int] = (),
    refine_edge: bool = True,
    step_idx: int = 0,
) -> Tuple[np.ndarray, List[Tuple[float, float]], List[int]]:
    """Warp `cur_raw_mask` by optical flow and refine via drift-guarded MobileSAM or GrabCut."""
    from maya_geotracker import mask_painter

    gh, gw = gray.shape[:2]
    total_px = float(max(1, gh * gw))
    warped = mask_painter.warp_mask_optical_flow(prev_gray, gray, cur_raw_mask)
    warped_area = int(np.count_nonzero(warped > 127))
    next_pts, next_lbls = _track_points_fb_lk(prev_gray, gray, cur_pts, cur_lbls) if cur_pts else ([], [])

    next_raw = warped
    if sam_engine is not None and warped_area > 0:
        p_pts, p_lbls, p_box = _derive_sam_prompts_from_mask(warped, next_pts, next_lbls)
        if p_box is not None:
            sam_raw, best_iou = sam_engine.predict_best_tracked_mask(
                bgr,
                warped,
                points_xy=p_pts,
                point_labels=p_lbls,
                box_xyxy=p_box,
                cache_key=img_p,
            )
            if sam_raw is not None:
                sam_area = int(np.count_nonzero(sam_raw > 127))
                area_ok = (
                    int(0.62 * warped_area) <= sam_area <= max(64, int(1.42 * warped_area))
                    and sam_area <= max(int(2.2 * seed_raw_area), 256)
                    and ((float(warped_area) / total_px >= 0.72) or (float(sam_area) / total_px < 0.85))
                )
                if best_iou >= 0.52 and area_ok:
                    next_raw = sam_raw
    elif refine_edge and (step_idx % 2 == 1) and warped_area > 0:
        gc_raw = _refine_warped_mask_grabcut(bgr, warped)
        gc_area = int(np.count_nonzero(gc_raw > 127))
        if int(0.62 * warped_area) <= gc_area <= max(64, int(1.42 * warped_area)):
            next_raw = gc_raw
    return next_raw, next_pts, next_lbls


def _blend_masks_sdf(mask_a_u8: np.ndarray, mask_b_u8: np.ndarray, w: float) -> np.ndarray:
    """Smoothly morph two binary masks via Signed Distance Field interpolation."""
    a_bin = (mask_a_u8 > 127).astype(np.uint8)
    b_bin = (mask_b_u8 > 127).astype(np.uint8)
    has_a = bool(np.any(a_bin))
    has_b = bool(np.any(b_bin))
    if not has_a and not has_b:
        return np.zeros(mask_a_u8.shape[:2], dtype=np.uint8)
    if not has_a:
        return np.where(b_bin > 0, 255, 0).astype(np.uint8) if w >= 0.5 else np.zeros(mask_a_u8.shape[:2], dtype=np.uint8)
    if not has_b:
        return np.where(a_bin > 0, 255, 0).astype(np.uint8) if w < 0.5 else np.zeros(mask_b_u8.shape[:2], dtype=np.uint8)
    sdf_a = cv2.distanceTransform(a_bin, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - a_bin, cv2.DIST_L2, 5)
    sdf_b = cv2.distanceTransform(b_bin, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - b_bin, cv2.DIST_L2, 5)
    blended = (1.0 - float(w)) * sdf_a + float(w) * sdf_b
    return np.where(blended > 0.0, 255, 0).astype(np.uint8)


def propagate_mask_range(
    seed_frame: int,
    seed_mask_u8: np.ndarray,
    start_frame: int,
    end_frame: int,
    mask_dir: str,
    refine_edge: bool = True,
    apply_to_state: bool = True,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
    seed_points: Optional[Sequence[Tuple[float, float]]] = None,
    seed_labels: Optional[Sequence[int]] = None,
    dilate_px: int = 0,
    feather_px: int = 0,
    use_sam: bool = True,
    direction: str = "both",
    frame_cb: Optional[
        Callable[[int, np.ndarray, np.ndarray, List[Tuple[float, float]], List[int]], None]
    ] = None,
    raw_seed_mask: Optional[np.ndarray] = None,
) -> Tuple[bool, int, str]:
    """Propagate mask forward/backward with un-dilated Optical Flow + drift-guarded MobileSAM AI."""
    from maya_geotracker import mask_painter

    if seed_mask_u8 is None or not np.any(seed_mask_u8 > 127):
        return False, 0, "Select or paint a mask on the current frame first."

    state = state_mod.GeoTrackerState.instance()
    cam = state.camera_transform
    img_plane = tracker.get_camera_image_plane(cam) if cam else None
    if not img_plane:
        return False, 0, "No Image Plane found on active camera."

    f0, f1 = min(int(start_frame), int(end_frame)), max(int(start_frame), int(end_frame))
    sf = max(f0, min(int(seed_frame), f1))

    if raw_seed_mask is not None and raw_seed_mask.shape == seed_mask_u8.shape and np.any(raw_seed_mask > 127):
        cur_raw_seed = np.where(raw_seed_mask > 127, 255, 0).astype(np.uint8)
    else:
        cur_raw_seed = _extract_raw_core_from_mask(seed_mask_u8, dilate_px=dilate_px)

    seed_raw_area = max(1, int(np.count_nonzero(cur_raw_seed > 127)))

    os.makedirs(mask_dir, exist_ok=True)
    seed_path = mask_painter.get_mask_file_path(mask_dir, sf, per_frame=True)
    mask_painter.save_painted_mask(seed_mask_u8, seed_path, feather_px=feather_px)

    seed_img_p = tracker.resolve_image_path_for_frame(img_plane, sf)
    seed_bgr = cv2.imread(seed_img_p, cv2.IMREAD_COLOR) if seed_img_p else None
    if seed_bgr is None:
        return False, 0, f"Cannot load seed image frame F{sf}."
    seed_gray = cv2.cvtColor(seed_bgr, cv2.COLOR_BGR2GRAY)
    sh_s, sw_s = seed_gray.shape[:2]
    if cur_raw_seed.shape[:2] != (sh_s, sw_s):
        cur_raw_seed = np.where(
            cv2.resize(cur_raw_seed, (sw_s, sh_s), interpolation=cv2.INTER_NEAREST) > 127, 255, 0
        ).astype(np.uint8)
        seed_raw_area = max(1, int(np.count_nonzero(cur_raw_seed > 127)))

    sam_engine = _get_sam_engine() if use_sam else None
    base_pts = list(seed_points) if seed_points else []
    base_lbls = list(seed_labels) if seed_labels else []

    if direction == "forward":
        dirs = (1,)
        total = max(1, f1 - sf + 1)
    elif direction == "backward":
        dirs = (-1,)
        total = max(1, sf - f0 + 1)
    else:
        dirs = (1, -1)
        total = max(1, f1 - f0 + 1)

    done = 1
    saved = 1
    first_path = seed_path if (direction != "forward" and sf == f0) or direction == "forward" else ""
    mode_tag = "MobileSAM AI" if sam_engine is not None else "Optical Flow"

    for step_dir in dirs:
        prev_gray = seed_gray
        cur_raw_mask = cur_raw_seed.copy()
        cur_pts = list(base_pts)
        cur_lbls = list(base_lbls)
        seq = range(sf + 1, f1 + 1) if step_dir == 1 else range(sf - 1, f0 - 1, -1)

        for step_idx, f_num in enumerate(seq):
            if cancel_cb and cancel_cb():
                break
            img_p = tracker.resolve_image_path_for_frame(img_plane, f_num)
            if not img_p or not os.path.isfile(img_p):
                continue
            bgr = cv2.imread(img_p, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            next_raw, next_pts, next_lbls = _track_one_step(
                prev_gray,
                gray,
                bgr,
                img_p,
                cur_raw_mask,
                seed_raw_area,
                sam_engine,
                cur_pts=cur_pts,
                cur_lbls=cur_lbls,
                refine_edge=refine_edge,
                step_idx=step_idx,
            )

            out_mask = _dilate_only(next_raw, dilate_px=dilate_px) if (dilate_px > 0 and np.any(next_raw > 127)) else next_raw
            out_p = mask_painter.get_mask_file_path(mask_dir, f_num, per_frame=True)
            if mask_painter.save_painted_mask(out_mask, out_p, feather_px=feather_px):
                saved += 1
                if (direction == "backward" and f_num == f0) or f_num == f0 or not first_path:
                    first_path = out_p

            cur_raw_mask = next_raw
            cur_pts = next_pts
            cur_lbls = next_lbls
            prev_gray = gray
            done += 1

            if frame_cb:
                disp_m = mask_painter.apply_mask_feather(out_mask, feather_px=feather_px) if feather_px > 0 else out_mask
                frame_cb(f_num, bgr, disp_m, cur_pts, cur_lbls)
            if progress_cb:
                progress_cb(done, total, f"Auto-Track Mask ({mode_tag}) F{f_num} [{done}/{total}]")

    dir_lbl = {"forward": f"F{sf}->F{f1}", "backward": f"F{sf}->F{f0}", "both": f"F{f0}..F{f1}"}.get(direction, f"F{f0}..F{f1}")
    msg = f"Tracked Mask ({mode_tag}) across {saved} frame(s) ({dir_lbl})."
    if apply_to_state:
        _finalize_mask_sequence_to_state(first_path or seed_path, msg)
    return True, saved, msg


def refine_mask_between_keyframes(
    key_frames: Sequence[int],
    mask_dir: str,
    dilate_px: int = 0,
    feather_px: int = 0,
    use_sam: bool = True,
    apply_to_state: bool = True,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_cb: Optional[Callable[[], bool]] = None,
    frame_cb: Optional[
        Callable[[int, np.ndarray, np.ndarray, List[Tuple[float, float]], List[int]], None]
    ] = None,
) -> Tuple[bool, int, str]:
    """Bidirectionally track & SDF-blend masks between consecutive Mask Keyframes."""
    from maya_geotracker import mask_painter

    sorted_keys = sorted({int(f) for f in key_frames})
    if len(sorted_keys) < 2:
        return False, 0, "Mark at least 2 Mask Keyframes (e.g. F1 and F60) to Refine Mask Keys."

    state = state_mod.GeoTrackerState.instance()
    cam = state.camera_transform
    img_plane = tracker.get_camera_image_plane(cam) if cam else None
    if not img_plane:
        return False, 0, "No Image Plane found on active camera."

    os.makedirs(mask_dir, exist_ok=True)
    sam_engine = _get_sam_engine() if use_sam else None
    mode_tag = "MobileSAM AI + SDF" if sam_engine is not None else "Optical Flow + SDF"

    # Load plate images & keyframe masks
    raw_keys: dict = {}
    orig_keys: dict = {}
    plate_cache: dict = {}
    ref_shape: Optional[Tuple[int, int]] = None

    for kf in sorted_keys:
        img_p = tracker.resolve_image_path_for_frame(img_plane, kf)
        if img_p and os.path.isfile(img_p):
            bgr = cv2.imread(img_p, cv2.IMREAD_COLOR)
            if bgr is not None:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                plate_cache[kf] = (img_p, bgr, gray)
                if ref_shape is None:
                    ref_shape = gray.shape[:2]

        k_path = mask_painter.get_mask_file_path(mask_dir, kf, per_frame=True)
        m_u8 = None
        if os.path.isfile(k_path) and ref_shape is not None:
            m_u8 = tracker.load_2d_occlusion_mask(k_path, kf, ref_shape[1], ref_shape[0], invert=False, strict_sequence=True)
        elif os.path.isfile(k_path):
            raw_m = cv2.imread(k_path, cv2.IMREAD_GRAYSCALE)
            if raw_m is not None:
                m_u8 = np.where(raw_m > 127, 255, 0).astype(np.uint8)
                ref_shape = m_u8.shape[:2]
        if m_u8 is None and ref_shape is not None:
            m_u8 = np.zeros(ref_shape, dtype=np.uint8)
        if m_u8 is not None:
            orig_keys[kf] = m_u8
            raw_keys[kf] = _extract_raw_core_from_mask(m_u8, dilate_px=dilate_px)
            mask_painter.save_painted_mask(m_u8, k_path, feather_px=feather_px)

    if ref_shape is None or len(raw_keys) < 2:
        return False, 0, "Could not load footage or keyframe masks for Refine Mask Keys."

    # Precompute progress count across all segments
    total_ops = 0
    for i in range(len(sorted_keys) - 1):
        fa, fb = sorted_keys[i], sorted_keys[i + 1]
        span = fb - fa
        if span <= 1:
            continue
        ha = bool(np.any(raw_keys.get(fa, 0) > 127))
        hb = bool(np.any(raw_keys.get(fb, 0) > 127))
        if ha and hb:
            total_ops += (span - 1) * 3  # fwd + bwd + blend
        elif ha or hb:
            total_ops += (span - 1)
        else:
            total_ops += (span - 1)
    total_ops = max(1, total_ops)
    done_ops = 0
    saved = len(sorted_keys)
    first_path = mask_painter.get_mask_file_path(mask_dir, sorted_keys[0], per_frame=True)

    def _get_plate(f_num: int):
        if f_num in plate_cache:
            return plate_cache[f_num]
        img_p = tracker.resolve_image_path_for_frame(img_plane, f_num)
        if not img_p or not os.path.isfile(img_p):
            return None
        bgr = cv2.imread(img_p, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        plate_cache[f_num] = (img_p, bgr, gray)
        return plate_cache[f_num]

    for seg_i in range(len(sorted_keys) - 1):
        fa, fb = sorted_keys[seg_i], sorted_keys[seg_i + 1]
        span = fb - fa
        if span <= 1:
            continue
        if cancel_cb and cancel_cb():
            break

        ka_raw = raw_keys[fa]
        kb_raw = raw_keys[fb]
        has_a = bool(np.any(ka_raw > 127))
        has_b = bool(np.any(kb_raw > 127))

        if not has_a and not has_b:
            empty_m = np.zeros(ref_shape, dtype=np.uint8)
            for f in range(fa + 1, fb):
                if cancel_cb and cancel_cb():
                    break
                out_p = mask_painter.get_mask_file_path(mask_dir, f, per_frame=True)
                if mask_painter.save_painted_mask(empty_m, out_p, feather_px=feather_px):
                    saved += 1
                pl = _get_plate(f)
                if frame_cb and pl is not None:
                    frame_cb(f, pl[1], empty_m, [], [])
                done_ops += 1
                if progress_cb:
                    progress_cb(done_ops, total_ops, f"[Refine Mask] F{f} (empty segment)")
            continue

        # Forward pass fa -> fb - 1
        fwd_raw: dict = {}
        if has_a:
            pl_a = _get_plate(fa)
            if pl_a is not None:
                prev_gray = pl_a[2]
                cur_m = ka_raw.copy()
                seed_area = max(1, int(np.count_nonzero(ka_raw > 127)))
                for idx_s, f in enumerate(range(fa + 1, fb)):
                    if cancel_cb and cancel_cb():
                        break
                    pl = _get_plate(f)
                    if pl is None:
                        fwd_raw[f] = cur_m.copy()
                        continue
                    nxt_m, _, _ = _track_one_step(
                        prev_gray, pl[2], pl[1], pl[0], cur_m, seed_area, sam_engine, refine_edge=True, step_idx=idx_s
                    )
                    fwd_raw[f] = nxt_m
                    cur_m = nxt_m
                    prev_gray = pl[2]
                    done_ops += 1
                    if progress_cb:
                        progress_cb(done_ops, total_ops, f"[Refine Mask Fwd] F{f} [{done_ops}/{total_ops}]")

        # Backward pass fb -> fa + 1
        bwd_raw: dict = {}
        if has_b:
            pl_b = _get_plate(fb)
            if pl_b is not None:
                prev_gray = pl_b[2]
                cur_m = kb_raw.copy()
                seed_area = max(1, int(np.count_nonzero(kb_raw > 127)))
                for idx_s, f in enumerate(range(fb - 1, fa, -1)):
                    if cancel_cb and cancel_cb():
                        break
                    pl = _get_plate(f)
                    if pl is None:
                        bwd_raw[f] = cur_m.copy()
                        continue
                    nxt_m, _, _ = _track_one_step(
                        prev_gray, pl[2], pl[1], pl[0], cur_m, seed_area, sam_engine, refine_edge=True, step_idx=idx_s
                    )
                    bwd_raw[f] = nxt_m
                    cur_m = nxt_m
                    prev_gray = pl[2]
                    done_ops += 1
                    if progress_cb:
                        progress_cb(done_ops, total_ops, f"[Refine Mask Bwd] F{f} [{done_ops}/{total_ops}]")

        # Blend & polish intermediate frames
        for f in range(fa + 1, fb):
            if cancel_cb and cancel_cb():
                break
            if has_a and has_b:
                t = float(f - fa) / float(span)
                w = t * t * (3.0 - 2.0 * t)
                ma = fwd_raw.get(f, ka_raw)
                mb = bwd_raw.get(f, kb_raw)
                fused = _blend_masks_sdf(ma, mb, w)

                if sam_engine is not None and np.any(fused > 127):
                    inter = int(np.count_nonzero((ma > 127) & (mb > 127)))
                    union = max(1, int(np.count_nonzero((ma > 127) | (mb > 127))))
                    if float(inter) / float(union) < 0.85:
                        pl = _get_plate(f)
                        if pl is not None:
                            p_pts, p_lbls, p_box = _derive_sam_prompts_from_mask(fused, [], [])
                            if p_box is not None:
                                sam_m, iou_f = sam_engine.predict_best_tracked_mask(
                                    pl[1], fused, points_xy=p_pts, point_labels=p_lbls, box_xyxy=p_box, cache_key=pl[0]
                                )
                                if sam_m is not None and iou_f >= 0.65:
                                    f_area = max(1, int(np.count_nonzero(fused > 127)))
                                    s_area = int(np.count_nonzero(sam_m > 127))
                                    if int(0.65 * f_area) <= s_area <= max(64, int(1.38 * f_area)):
                                        fused = sam_m
                done_ops += 1
            elif has_a:
                fused = fwd_raw.get(f, ka_raw)
            else:
                fused = bwd_raw.get(f, kb_raw)

            out_mask = _dilate_only(fused, dilate_px=dilate_px) if (dilate_px > 0 and np.any(fused > 127)) else fused
            out_p = mask_painter.get_mask_file_path(mask_dir, f, per_frame=True)
            if mask_painter.save_painted_mask(out_mask, out_p, feather_px=feather_px):
                saved += 1

            pl = _get_plate(f)
            if frame_cb and pl is not None:
                disp_m = mask_painter.apply_mask_feather(out_mask, feather_px=feather_px) if feather_px > 0 else out_mask
                frame_cb(f, pl[1], disp_m, [], [])
            if progress_cb:
                progress_cb(done_ops, total_ops, f"[Refine Mask] Blended F{f} [{done_ops}/{total_ops}]")

    msg = f"Refined {len(sorted_keys) - 1} segment(s) ({mode_tag}) across Mask Keys {sorted_keys}."
    if apply_to_state:
        _finalize_mask_sequence_to_state(first_path, msg)
    return True, saved, msg
