"""Preprocessing operations.

Each op is a pure function ``(img, **params) -> img`` registered by name so that
pipelines are declared in config and every op can be ablated independently.
Ops accept BGR (H,W,3) or grayscale (H,W) uint8 and return uint8.

Being registered here does NOT put an op in the default pipeline: promotion
requires a held-out ablation result (see ``configs/promotions.yaml``).
"""
from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

OpFn = Callable[..., np.ndarray]
OPS: dict[str, OpFn] = {}


def register(name: str) -> Callable[[OpFn], OpFn]:
    def deco(fn: OpFn) -> OpFn:
        if name in OPS:
            raise ValueError(f"duplicate op {name}")
        OPS[name] = fn
        return fn
    return deco


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _per_channel(img: np.ndarray, fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    if img.ndim == 2:
        return fn(img)
    return cv2.merge([fn(c) for c in cv2.split(img)])


# ---------------------------------------------------------------- colour / exposure
@register("to_gray")
def to_gray(img: np.ndarray) -> np.ndarray:
    return _gray(img)


@register("gray_world_wb")
def gray_world_wb(img: np.ndarray) -> np.ndarray:
    """Grey-world white balance: equalise channel means."""
    if img.ndim == 2:
        return img
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0) + 1e-6
    f *= means.mean() / means
    return np.clip(f, 0, 255).astype(np.uint8)


@register("auto_levels")
def auto_levels(img: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0) -> np.ndarray:
    """Percentile contrast stretch (exposure normalisation)."""
    def stretch(c: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(c, [low_pct, high_pct])
        if hi - lo < 1:
            return c
        return np.clip((c.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return _per_channel(img, stretch)


@register("clahe")
def clahe(img: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    if img.ndim == 2:
        return op.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = op.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------- glare / illumination
@register("flatfield")
def flatfield(img: np.ndarray, sigma_frac: float = 0.15) -> np.ndarray:
    """Divide out low-frequency illumination (glare gradients, vignetting)."""
    h, w = img.shape[:2]
    sigma = max(3.0, sigma_frac * max(h, w))

    def ff(c: np.ndarray) -> np.ndarray:
        f = c.astype(np.float32) + 1.0
        bg = cv2.GaussianBlur(f, (0, 0), sigma)
        out = f / bg
        out = (out - out.min()) / max(out.max() - out.min(), 1e-6)
        return (out * 255).astype(np.uint8)
    return _per_channel(img, ff)


# ---------------------------------------------------------------- moiré / noise / blur
@register("moire_suppress")
def moire_suppress(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Low-pass to attenuate high-frequency interference from the display pixel grid."""
    return cv2.GaussianBlur(img, (0, 0), sigma)


@register("median")
def median(img: np.ndarray, k: int = 3) -> np.ndarray:
    return cv2.medianBlur(img, k)


@register("denoise_nlm")
def denoise_nlm(img: np.ndarray, h: float = 7.0) -> np.ndarray:
    if img.ndim == 2:
        return cv2.fastNlMeansDenoising(img, None, h, 7, 21)
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


@register("unsharp")
def unsharp(img: np.ndarray, sigma: float = 1.5, amount: float = 1.0) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


# ---------------------------------------------------------------- text-crop specific
@register("normalize_polarity")
def normalize_polarity(img: np.ndarray) -> np.ndarray:
    """Make text dark-on-light. Text is assumed to be the minority Otsu class."""
    g = _gray(img)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright_frac = float((th > 0).mean())
    if bright_frac < 0.5:  # bright pixels are the minority -> light text on dark bg
        return 255 - img
    return img


@register("rescale_height")
def rescale_height(img: np.ndarray, height: int = 48, max_upscale: float = 6.0) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(height / max(h, 1), max_upscale)
    if abs(s - 1) < 0.05:
        return img
    interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    return cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=interp)


@register("binarize_otsu")
def binarize_otsu(img: np.ndarray) -> np.ndarray:
    _, th = cv2.threshold(_gray(img), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


@register("binarize_adaptive")
def binarize_adaptive(img: np.ndarray, block: int = 31, c: int = 10) -> np.ndarray:
    return cv2.adaptiveThreshold(_gray(img), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block | 1, c)


@register("pad")
def pad(img: np.ndarray, frac: float = 0.15) -> np.ndarray:
    """Replicate-border padding: recognisers degrade when glyphs touch the crop edge."""
    h = img.shape[0]
    p = max(2, int(round(h * frac)))
    return cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)
