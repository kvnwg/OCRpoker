"""Physically-motivated simulation of photographing a display.

Pipeline (each stage parameterised and recorded in sample metadata so that
failures can be attributed to factors):

  display subpixel grid (moiré source)
  -> pinhole projection of the screen plane (perspective, distance, angle)
  -> scene composite (background, bezel)
  -> occluder -> glare/reflection
  -> radial lens distortion
  -> motion blur / defocus
  -> exposure, gamma, white balance
  -> sensor noise
  -> JPEG compression (applied at write time with the sampled quality)

The individual photometric ops are also exported for use as training-time
augmentations (``visrec.augment``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


# ---------------------------------------------------------------- photometric ops
def motion_blur(img: np.ndarray, length: float, angle_deg: float) -> np.ndarray:
    if length < 1.0:
        return img
    k = int(math.ceil(length)) | 1
    ker = np.zeros((k, k), np.float32)
    c = k // 2
    dx, dy = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    for t in np.linspace(-length / 2, length / 2, max(2, int(length * 2))):
        ker[int(round(c + t * dy)) % k, int(round(c + t * dx)) % k] = 1
    ker /= ker.sum()
    return cv2.filter2D(img, -1, ker, borderType=cv2.BORDER_REFLECT)


def defocus(img: np.ndarray, radius: float) -> np.ndarray:
    if radius < 0.5:
        return img
    r = int(math.ceil(radius))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    ker = ((x ** 2 + y ** 2) <= radius ** 2).astype(np.float32)
    ker = cv2.GaussianBlur(ker, (0, 0), 0.5)
    ker /= ker.sum()
    return cv2.filter2D(img, -1, ker, borderType=cv2.BORDER_REFLECT)


def exposure_wb(img: np.ndarray, gain: float = 1.0, gamma: float = 1.0,
                wb: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    f = img.astype(np.float32) / 255.0
    f = f * gain
    if img.ndim == 3:
        f = f * np.array(wb, np.float32)[None, None, :]  # BGR gains
    f = np.clip(f, 0, 1) ** gamma
    return (f * 255 + 0.5).astype(np.uint8)


def sensor_noise(img: np.ndarray, rng: np.random.Generator, sigma_read: float, shot: float = 0.0) -> np.ndarray:
    if sigma_read <= 0 and shot <= 0:
        return img
    f = img.astype(np.float32)
    std = np.sqrt(sigma_read ** 2 + shot * f)
    f += rng.standard_normal(f.shape).astype(np.float32) * std
    return np.clip(f, 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


def add_glare(img: np.ndarray, center: tuple[float, float], sigma: float, intensity: float,
              tint: tuple[float, float, float] = (1.0, 1.0, 1.0), mask: np.ndarray | None = None) -> np.ndarray:
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    g = np.exp(-((x - center[0]) ** 2 + (y - center[1]) ** 2) / (2 * sigma ** 2)) * intensity
    if mask is not None:
        g *= mask
    f = img.astype(np.float32)
    add = g[:, :, None] * 255.0 * np.array(tint, np.float32)[None, None, :] if img.ndim == 3 else g * 255.0
    # glare both adds light and washes out contrast
    f = f * (1 - 0.5 * (g[:, :, None] if img.ndim == 3 else g)) + add
    return np.clip(f, 0, 255).astype(np.uint8)


def lens_distort(img: np.ndarray, k1: float, k2: float = 0.0) -> np.ndarray:
    """Radial distortion as a backward map: D(p) = U(c + (p-c)(1 + k1 r^2 + k2 r^4))."""
    if abs(k1) < 1e-6 and abs(k2) < 1e-6:
        return img
    h, w = img.shape[:2]
    cx, cy, rn = (w - 1) / 2, (h - 1) / 2, math.hypot(w / 2, h / 2)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = (x - cx) / rn, (y - cy) / rn
    r2 = dx * dx + dy * dy
    s = 1 + k1 * r2 + k2 * r2 * r2
    return cv2.remap(img, (cx + dx * s * rn).astype(np.float32), (cy + dy * s * rn).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def lens_distort_points(pts: np.ndarray, size: tuple[int, int], k1: float, k2: float = 0.0) -> np.ndarray:
    """Where an undistorted point lands in the distorted image (inverse of the backward map)."""
    if abs(k1) < 1e-6 and abs(k2) < 1e-6:
        return pts.astype(np.float32)
    w, h = size
    cx, cy, rn = (w - 1) / 2, (h - 1) / 2, math.hypot(w / 2, h / 2)
    u = (pts - np.array([cx, cy])) / rn
    d = u.copy()
    for _ in range(50):
        r2 = (d ** 2).sum(axis=1, keepdims=True)
        d = u / (1 + k1 * r2 + k2 * r2 * r2)
    return (d * rn + np.array([cx, cy])).astype(np.float32)


# ---------------------------------------------------------------- geometry
def _rot(yaw: float, pitch: float, roll: float) -> np.ndarray:
    y, p, r = map(math.radians, (yaw, pitch, roll))
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def project_plane(rect_wh: tuple[float, float], out_size: tuple[int, int], yaw: float, pitch: float,
                  roll: float, screen_frac: float, offset: tuple[float, float], hfov_deg: float = 62.0,
                  expand: float = 0.0) -> np.ndarray:
    """Project a planar rectangle (aspect from rect_wh, width normalised to 1) into the camera."""
    W, H = out_size
    f = (W / 2) / math.tan(math.radians(hfov_deg) / 2)
    aspect = rect_wh[1] / rect_wh[0]
    hw, hh = 0.5 + expand, aspect * 0.5 + expand
    obj = np.array([[-hw, -hh, 0], [hw, -hh, 0], [hw, hh, 0], [-hw, hh, 0]], np.float64)
    d = f / (screen_frac * W)  # distance s.t. the unrotated screen spans screen_frac of the frame
    R = _rot(yaw, pitch, roll)
    P = obj @ R.T + np.array([offset[0] * d * W / f, offset[1] * d * H / f, d])
    uv = P[:, :2] / P[:, 2:3] * f + np.array([W / 2, H / 2])
    return uv.astype(np.float32)


# ---------------------------------------------------------------- full capture
@dataclass
class CaptureParams:
    out_size: tuple[int, int] = (1600, 1200)
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    screen_frac: float = 0.75
    offset: tuple[float, float] = (0.0, 0.0)
    hfov_deg: float = 62.0
    bezel: float = 0.025
    bezel_color: tuple[int, int, int] = (18, 18, 20)
    moire: float = 0.0
    glare: list[dict[str, float]] = field(default_factory=list)  # {u, v, sigma, intensity} in screen-normalised coords
    lens_k1: float = 0.0
    motion_len: float = 0.0
    motion_angle: float = 0.0
    defocus: float = 0.0
    gain: float = 1.0
    gamma: float = 1.0
    wb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    noise_sigma: float = 2.0
    shot_noise: float = 0.05
    jpeg_quality: int = 90
    occluder: dict[str, Any] | None = None  # {u, v, rx, ry, angle, color}

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        for k, v in d.items():
            if isinstance(v, tuple):
                d[k] = list(v)
            elif isinstance(v, float):
                d[k] = round(v, 4)
        return d


@dataclass
class Capture:
    image: np.ndarray                 # BGR, before JPEG (JPEG applied at write)
    quad: np.ndarray                  # screen active-area corners in the output image
    visible_frac: dict[str, float]    # per field: fraction of its ink box visible (not occluded / in frame)
    text_px: dict[str, float]         # per field: projected ink-box height in output pixels


def _background(size: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    W, H = size
    c0 = rng.integers(30, 200, 3).astype(np.float32)
    c1 = rng.integers(30, 200, 3).astype(np.float32)
    t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    bg = c0 * (1 - t) + c1 * t
    bg = np.repeat(bg, W, axis=1)
    bg += cv2.GaussianBlur(rng.standard_normal((H, W, 1)).astype(np.float32) * 25, (0, 0), 3)[:, :, None]
    for _ in range(int(rng.integers(1, 5))):  # clutter
        x0, y0 = int(rng.integers(0, W)), int(rng.integers(0, H))
        cv2.rectangle(bg, (x0, y0), (x0 + int(rng.integers(40, W // 3)), y0 + int(rng.integers(40, H // 3))),
                      rng.integers(0, 255, 3).tolist(), -1)
    return np.clip(bg, 0, 255).astype(np.uint8)


def _subpixel_panel(screen: np.ndarray, strength: float) -> np.ndarray:
    """Upsample 3x with an RGB-stripe subpixel mask: the aliasing source of moiré."""
    up = cv2.resize(screen, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST).astype(np.float32)
    h, w = up.shape[:2]
    mask = np.zeros((h, w, 3), np.float32)
    cols = np.arange(w) % 3
    for ch_bgr, sub in ((2, 0), (1, 1), (0, 2)):  # R, G, B stripes
        mask[:, cols == sub, ch_bgr] = 1.0
    mask[np.arange(h) % 3 == 2] *= 0.55  # inter-row gap
    out = up * ((1 - strength) + strength * mask * 2.2)
    return np.clip(out, 0, 255).astype(np.uint8)


def capture(screen: np.ndarray, ink_boxes: dict[str, tuple[int, int, int, int]], p: CaptureParams,
            rng: np.random.Generator, fit_in_frame: bool = True, background: np.ndarray | None = None) -> Capture:
    """Simulate a photo of ``screen``. ``p`` may be modified (screen_frac/offset) to fit the frame.

    ``background`` (optional, BGR of size ``p.out_size``) replaces the random scene background, e.g. to
    keep the same room behind a tripod-mounted camera across shots.
    """
    Hs, Ws = screen.shape[:2]
    W, H = p.out_size
    if fit_in_frame:
        for _ in range(30):
            q = project_plane((Ws, Hs), p.out_size, p.yaw, p.pitch, p.roll, p.screen_frac, p.offset,
                              p.hfov_deg, expand=p.bezel)
            q = lens_distort_points(q, p.out_size, p.lens_k1)
            if (q[:, 0] >= 2).all() and (q[:, 0] <= W - 3).all() and (q[:, 1] >= 2).all() and (q[:, 1] <= H - 3).all():
                break
            p.screen_frac *= 0.95
            p.offset = (p.offset[0] * 0.8, p.offset[1] * 0.8)
    quad = project_plane((Ws, Hs), p.out_size, p.yaw, p.pitch, p.roll, p.screen_frac, p.offset, p.hfov_deg)
    bezel_quad = project_plane((Ws, Hs), p.out_size, p.yaw, p.pitch, p.roll, p.screen_frac, p.offset,
                               p.hfov_deg, expand=p.bezel)
    src = np.array([[0, 0], [Ws, 0], [Ws, Hs], [0, Hs]], np.float32)
    Hm = cv2.getPerspectiveTransform(src, quad)

    img = _background(p.out_size, rng) if background is None else background.copy()
    cv2.fillConvexPoly(img, bezel_quad.astype(np.int32), p.bezel_color, lineType=cv2.LINE_AA)

    scale = cv2.norm(quad[1] - quad[0]) / Ws
    if p.moire > 0:
        panel = _subpixel_panel(screen, p.moire)
        S = np.diag([1 / 3, 1 / 3, 1]).astype(np.float64)
        warped = cv2.warpPerspective(panel, Hm @ S, p.out_size, flags=cv2.INTER_LINEAR)
    else:
        src_img = cv2.GaussianBlur(screen, (0, 0), 0.45 / scale) if scale < 0.9 else screen  # optical low-pass
        warped = cv2.warpPerspective(src_img, Hm, p.out_size, flags=cv2.INTER_LINEAR)
    smask = cv2.warpPerspective(np.full((Hs, Ws), 255, np.uint8), Hm, p.out_size, flags=cv2.INTER_LINEAR)
    a = (smask.astype(np.float32) / 255.0)[:, :, None]
    img = (warped.astype(np.float32) * a + img.astype(np.float32) * (1 - a)).astype(np.uint8)

    # occluder (e.g. finger, object) — computed in undistorted camera space
    occ = np.zeros((H, W), np.uint8)
    if p.occluder:
        o = p.occluder
        c = cv2.perspectiveTransform(np.array([[[o["u"] * Ws, o["v"] * Hs]]], np.float32), Hm)[0, 0]
        axes = (int(o["rx"] * scale * Ws), int(o["ry"] * scale * Hs))
        cv2.ellipse(occ, (int(c[0]), int(c[1])), axes, o["angle"], 0, 360, 255, -1)
        col = np.array(o["color"], np.float32)
        img = np.where(occ[:, :, None] > 0, (img * 0.15 + col * 0.85).astype(np.uint8), img)

    for g in p.glare:
        c = cv2.perspectiveTransform(np.array([[[g["u"] * Ws, g["v"] * Hs]]], np.float32), Hm)[0, 0]
        img = add_glare(img, (float(c[0]), float(c[1])), g["sigma"] * scale * Ws, g["intensity"],
                        mask=smask.astype(np.float32) / 255.0)

    img = lens_distort(img, p.lens_k1)
    occ = lens_distort(occ, p.lens_k1)
    quad = lens_distort_points(quad, p.out_size, p.lens_k1)

    # field visibility & text size, measured in the final (distorted) image geometry
    visible, text_px = {}, {}
    for name, (x0, y0, x1, y1) in ink_boxes.items():
        poly = cv2.perspectiveTransform(np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], np.float32), Hm)[0]
        poly = lens_distort_points(poly, p.out_size, p.lens_k1)
        m = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(m, np.round(poly).astype(np.int32), 255)
        full = max(cv2.contourArea(poly), 1.0)
        inframe = float((m > 0).sum())
        vis = (inframe - float(((m > 0) & (occ > 0)).sum())) / full
        visible[name] = float(np.clip(vis, 0, 1))
        text_px[name] = float((np.linalg.norm(poly[3] - poly[0]) + np.linalg.norm(poly[2] - poly[1])) / 2)
    img = motion_blur(img, p.motion_len, p.motion_angle)
    img = defocus(img, p.defocus)
    img = exposure_wb(img, p.gain, p.gamma, p.wb)
    img = sensor_noise(img, rng, p.noise_sigma, p.shot_noise)
    return Capture(img, quad, visible, text_px)
