"""Image preprocessing shared by the offline pipeline, streaming benchmark and
baselines.

Implements paper details:
  * static branch: pretrained U-Net fabric segmentation -> crop -> Gabor
    texture enhancement (Sec. II-A);
  * dynamic branch: grayscale, Gaussian smoothing (sigma=1.5, 5x5), Laplacian
    enhancement -> ROI crop -> 3x3 max-Sobel-gradient patch selection
    (Algorithm 1, Sec. II-B, Table IX).
"""
from __future__ import annotations

import functools
from typing import Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Gabor texture enhancement
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=8)
def _gabor_kernels(thetas: Tuple[float, ...] = (0.0, 45.0, 90.0, 135.0),
                   sigmas: Tuple[float, ...] = (2.5, 4.0),
                   ksize: int = 9):
    kernels = []
    for theta in thetas:
        for sigma in sigmas:
            lam = 2.0 * np.pi * sigma / 1.2
            kern = cv2.getGaborKernel((ksize, ksize), sigma, np.deg2rad(theta),
                                      lam, 0.55, 0.0, ktype=cv2.CV_32F)
            kern = kern - kern.mean()
            kernels.append(kern)
    return tuple(kernels)


def gabor_enhance(rgb: np.ndarray, strength: float = 0.45) -> np.ndarray:
    """Enhance luminance texture while preserving chroma (colour cues)."""
    img = rgb.astype(np.float32) / 255.0
    y = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    energy = np.zeros_like(y)
    for kern in _gabor_kernels():
        energy += np.abs(cv2.filter2D(y, cv2.CV_32F, kern))
    energy /= len(_gabor_kernels())
    energy = np.clip(energy / (np.percentile(energy, 99) + 1e-6), 0.0, 1.0)
    y_enh = np.clip(y + strength * energy, 0.0, 1.0)
    gain = y_enh / np.maximum(y, 1e-3)
    out = np.clip(img * gain[..., None], 0.0, 1.0)
    return (out * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Static branch crop
# ---------------------------------------------------------------------------
def mask_to_bbox(mask: np.ndarray, margin_ratio: float = 0.04) -> Optional[Tuple[int, int, int, int]]:
    if mask is None:
        return None
    mask = (mask > 0).astype(np.uint8)
    if mask.sum() < 16:
        return None
    ys, xs = np.where(mask > 0)
    h, w = mask.shape
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    my = int(round((y1 - y0) * margin_ratio))
    mx = int(round((x1 - x0) * margin_ratio))
    return (max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my))


def crop_and_resize(rgb: np.ndarray, box: Tuple[int, int, int, int],
                    size: int) -> np.ndarray:
    x0, y0, x1, y1 = box
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        crop = rgb
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Dynamic branch preprocessing
# ---------------------------------------------------------------------------
def dynamic_gray(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray = cv2.GaussianBlur(gray, (5, 5), 1.5)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return np.clip(gray - 0.45 * lap, 0.0, 1.0)


def sobel_energy(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.abs(gx) + np.abs(gy)


def select_block(gray_roi: np.ndarray, block: str = "max_grad",
                 rng: Optional[np.random.Generator] = None) -> Tuple[int, int]:
    """Return (row, col) of the selected 3x3 block."""
    if block == "center":
        return 1, 1
    if block == "random":
        r = int(rng.integers(0, 3)) if rng is not None else 1
        c = int(rng.integers(0, 3)) if rng is not None else 1
        return (1, 1) if (r, c) == (1, 1) else (r, c)
    if block != "max_grad":
        raise ValueError(f"Unknown block selection {block!r}")
    energy = sobel_energy(gray_roi)
    h, w = energy.shape
    best, best_score = (1, 1), -1.0
    for r in range(3):
        for c in range(3):
            y0, y1 = int(r * h / 3), int((r + 1) * h / 3)
            x0, x1 = int(c * w / 3), int((c + 1) * w / 3)
            score = float(energy[y0:y1, x0:x1].sum())
            if score > best_score:
                best, best_score = (r, c), score
    return best


def extract_dynamic_patch(rgb: np.ndarray, roi_mask: np.ndarray, roi_size: int,
                          patch_size: int, block: str, rng: Optional[np.random.Generator],
                          dynamic_input: str = "selected_patch") -> np.ndarray:
    gray = dynamic_gray(rgb)
    box = mask_to_bbox(roi_mask, margin_ratio=0.0)
    if box is None:
        box = (0, 0, gray.shape[1], gray.shape[0])
    x0, y0, x1, y1 = box
    roi = gray[y0:y1, x0:x1]
    roi = cv2.resize(roi, (roi_size, roi_size), interpolation=cv2.INTER_AREA)
    if dynamic_input == "whole_roi":
        patch = roi
    else:
        r, c = select_block(roi, block, rng)
        h, w = roi.shape
        y0, y1 = int(r * h / 3), int((r + 1) * h / 3)
        x0, x1 = int(c * w / 3), int((c + 1) * w / 3)
        patch = roi[y0:y1, x0:x1]
    patch = cv2.resize(patch, (patch_size, patch_size), interpolation=cv2.INTER_AREA)
    return patch.astype(np.float32)
