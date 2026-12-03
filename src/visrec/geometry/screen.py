"""Screen-boundary localisation and perspective rectification.

The detector is classical (edges + contour quads, scored by area, rectangularity
and aspect agreement). It is deliberately simple and fully measurable; its
accuracy is reported separately from OCR accuracy (``eval`` runs both an
oracle-quad and a detected-quad configuration) so that geometry failures are
never mistaken for recognition failures.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..types import ScreenLocalization


def order_quad(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]  # clockwise in image coords starting near -pi (left)
    # rotate so the first point is the one with the smallest x+y (top-left)
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def quad_area(q: np.ndarray) -> float:
    return float(cv2.contourArea(np.asarray(q, np.float32).reshape(-1, 1, 2)))


def quad_aspect(q: np.ndarray) -> float:
    q = order_quad(q)
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return float(w / max(h, 1e-6))


def quad_iou(a: np.ndarray, b: np.ndarray) -> float:
    a = order_quad(a).astype(np.float32)
    b = order_quad(b).astype(np.float32)
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = quad_area(a) + quad_area(b) - inter
    return float(inter / union) if union > 0 else 0.0


def corner_error(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean corner distance, normalised by the GT quad diagonal."""
    p, g = order_quad(pred), order_quad(gt)
    diag = np.linalg.norm(g[2] - g[0])
    return float(np.linalg.norm(p - g, axis=1).mean() / max(diag, 1e-6))


def rectify(img: np.ndarray, quad: np.ndarray, width: int, height: int) -> np.ndarray:
    src = order_quad(quad)
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, H, (width, height), flags=cv2.INTER_AREA if _is_downscale(src, width, height)
                               else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _is_downscale(src: np.ndarray, width: int, height: int) -> bool:
    w = np.linalg.norm(src[1] - src[0])
    return w > width * 1.2


@dataclass
class ContourScreenDetector:
    """Find the dominant convex quadrilateral (the display's active area)."""
    max_side: int = 960
    min_area_frac: float = 0.08
    expected_aspect: float | None = None
    aspect_tolerance: float = 0.35  # relative
    refine_corners: bool = True

    name: str = "contour"

    def detect(self, img: np.ndarray) -> ScreenLocalization:
        h, w = img.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else img
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        area_img = gray.shape[0] * gray.shape[1]

        candidates: list[tuple[float, np.ndarray]] = []
        for edges in self._edge_maps(gray):
            contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:12]
            for c in contours:
                hull = cv2.convexHull(c)
                if cv2.contourArea(hull) < self.min_area_frac * area_img:
                    continue
                quad = _approx_quad(hull)
                if quad is None:
                    continue
                score = self._score(quad, c, hull, area_img)
                if score > 0:
                    candidates.append((score, quad))

        if not candidates:
            return ScreenLocalization(None, 0.0, self.name)
        score, quad = max(candidates, key=lambda t: t[0])
        quad = order_quad(quad / scale)
        if self.refine_corners:
            quad = _refine(img, quad)
        return ScreenLocalization(quad, float(min(score, 1.0)), self.name)

    def _edge_maps(self, gray: np.ndarray):
        med = float(np.median(gray))
        lo, hi = int(max(0, 0.66 * med)), int(min(255, 1.33 * med + 20))
        e = cv2.Canny(gray, lo, hi)
        yield cv2.dilate(e, np.ones((3, 3), np.uint8), iterations=2)
        e2 = cv2.Canny(gray, 10, 40)
        yield cv2.morphologyEx(e2, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)

    def _score(self, quad: np.ndarray, contour: np.ndarray, hull: np.ndarray, area_img: float) -> float:
        qa = quad_area(quad)
        if qa <= 0:
            return 0.0
        area_frac = qa / area_img
        if area_frac > 0.98:  # the image border itself
            return 0.0
        rect = min(1.0, cv2.contourArea(hull) / qa)
        aspect_term = 1.0
        if self.expected_aspect:
            rel = abs(quad_aspect(quad) - self.expected_aspect) / self.expected_aspect
            if rel > self.aspect_tolerance:
                return 0.0
            aspect_term = 1.0 - rel / self.aspect_tolerance * 0.5
        return float(np.sqrt(area_frac) * rect * aspect_term)


def _approx_quad(hull: np.ndarray) -> np.ndarray | None:
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.08, 15):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)
        if len(approx) < 4:
            break
    return None


def _refine(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pts = quad.reshape(-1, 1, 2).astype(np.float32).copy()
    win = max(3, int(min(img.shape[:2]) * 0.006))
    try:
        cv2.cornerSubPix(gray, pts, (win, win), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
    except cv2.error:
        return quad
    refined = pts.reshape(4, 2)
    # reject refinements that wander far (corner snapped to a UI element)
    if np.linalg.norm(refined - quad, axis=1).max() > 3 * win:
        return quad
    return order_quad(refined)


class FixedQuadDetector:
    """Use a quad supplied out-of-band (manual annotation, tripod session, oracle)."""
    name = "fixed"

    def __init__(self, quad: np.ndarray):
        self.quad = order_quad(quad)

    def detect(self, img: np.ndarray) -> ScreenLocalization:
        return ScreenLocalization(self.quad.copy(), 1.0, self.name)
