"""Fiducial ring around each slide: AprilTag 36h11 markers that carry the slide ID and give
the screen quad without manual labelling.

Coordinate convention (matches ``geometry.screen.rectify``): a point (u, v) is a position in
pixel-centre coordinates, i.e. pixel (i, j) has its centre at (j, i). A tag drawn on pixels
[x, x+t) x [y, y+t) therefore has outer corners at (x-0.5, y-0.5) ... (x+t-0.5, y+t-0.5), and
content drawn on pixels [x0, x0+W) has the rectification corners (x0, y0) ... (x0+W-1, y0+H-1).

Slide layout (all positions in slide pixels)::

    black display background
      white ring of thickness b around the content rectangle, holding 10 tags:
        4 corner tags      ids 0..3  (TL, TR, BR, BL): fixed, geometry only
        3 "hi" digit tags  top 1/3, bottom 1/3, left middle   } slide code = hi * B + lo,
        3 "lo" digit tags  top 2/3, bottom 2/3, right middle  } each digit present 3 times
      content (the interface render) inside the ring

Hi and lo digits use disjoint id ranges, so every data tag is self-describing and the code can
be read even without geometry. All decoded copies of a digit must agree, otherwise the frame is
rejected as a conflict (this is how rolling-shutter tears between two slides are caught).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

TAG_DICT_NAME = "DICT_APRILTAG_36h11"
CORNER_IDS = (0, 1, 2, 3)          # TL, TR, BR, BL
DIGIT_BASE = 288                    # ids [10, 298) = hi digits, [298, 586) = lo digits
HI_OFFSET = 10
LO_OFFSET = HI_OFFSET + DIGIT_BASE
MAX_CODE = DIGIT_BASE * DIGIT_BASE - 1


def get_dictionary() -> "cv2.aruco.Dictionary":
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, TAG_DICT_NAME))


def encode_code(code: int) -> tuple[int, int]:
    """Slide code -> (hi tag id, lo tag id)."""
    if not 0 <= code <= MAX_CODE:
        raise ValueError(f"slide code {code} outside [0, {MAX_CODE}]")
    return HI_OFFSET + code // DIGIT_BASE, LO_OFFSET + code % DIGIT_BASE


def tag_role(tag_id: int) -> str | None:
    if tag_id in CORNER_IDS:
        return "corner"
    if HI_OFFSET <= tag_id < LO_OFFSET:
        return "hi"
    if LO_OFFSET <= tag_id < LO_OFFSET + DIGIT_BASE:
        return "lo"
    return None


# ------------------------------------------------------------------------- geometry
@dataclass(frozen=True)
class TagSlot:
    role: str                 # corner | hi | lo
    index: int                # corner index (0..3) or copy index for digits
    x: int                    # top-left pixel of the tag on the slide
    y: int
    size: int

    def corners(self) -> np.ndarray:
        """Outer corners TL, TR, BR, BL in slide pixel-centre coordinates."""
        x, y, t = self.x - 0.5, self.y - 0.5, self.size
        return np.array([[x, y], [x + t, y], [x + t, y + t], [x, y + t]], np.float64)

    def center(self) -> np.ndarray:
        return np.array([self.x + self.size / 2 - 0.5, self.y + self.size / 2 - 0.5])


@dataclass(frozen=True)
class RingGeometry:
    display: tuple[int, int]                  # slide size = display resolution (W, H)
    content_rect: tuple[int, int, int, int]   # x0, y0, x1, y1 (pixel edges, exclusive end)
    ring_rect: tuple[int, int, int, int]      # outer edge of the white ring (exclusive end)
    ring_px: int
    tag_px: int
    slots: tuple[TagSlot, ...]

    @property
    def content_size(self) -> tuple[int, int]:
        x0, y0, x1, y1 = self.content_rect
        return x1 - x0, y1 - y0

    def content_corners(self) -> np.ndarray:
        """Rectification corners of the content (TL, TR, BR, BL), slide coordinates."""
        x0, y0, x1, y1 = self.content_rect
        return np.array([[x0, y0], [x1 - 1, y0], [x1 - 1, y1 - 1], [x0, y1 - 1]], np.float64)

    def content_edges(self) -> np.ndarray:
        """Outer pixel edges of the content area (for masks / polygons)."""
        x0, y0, x1, y1 = self.content_rect
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64) - 0.5

    def ring_edges(self) -> np.ndarray:
        X0, Y0, X1, Y1 = self.ring_rect
        return np.array([[X0, Y0], [X1, Y0], [X1, Y1], [X0, Y1]], np.float64) - 0.5

    def content_box_to_slide(self, box: tuple[float, float, float, float]) -> np.ndarray:
        """A pixel-edge box on the content canvas -> its 4 corners in slide coordinates."""
        x0, y0 = self.content_rect[:2]
        bx0, by0, bx1, by1 = box
        return np.array([[x0 + bx0, y0 + by0], [x0 + bx1, y0 + by0], [x0 + bx1, y0 + by1],
                         [x0 + bx0, y0 + by1]], np.float64) - 0.5

    def to_dict(self) -> dict[str, Any]:
        return {"display": list(self.display), "content_rect": list(self.content_rect),
                "ring_rect": list(self.ring_rect), "ring_px": self.ring_px, "tag_px": self.tag_px,
                "tag_dict": TAG_DICT_NAME,
                "slots": [{"role": s.role, "index": s.index, "x": s.x, "y": s.y, "size": s.size}
                          for s in self.slots]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RingGeometry":
        return cls(tuple(d["display"]), tuple(d["content_rect"]), tuple(d["ring_rect"]), int(d["ring_px"]),
                   int(d["tag_px"]), tuple(TagSlot(**s) for s in d["slots"]))


def fit_content(display: tuple[int, int], content_size: tuple[int, int], ring_frac: float) -> tuple[int, int, int]:
    """Largest content size (same aspect) that fits the display inside a ring. Returns (w, h, ring_px)."""
    W, H = display
    b = max(24, int(round(ring_frac * min(W, H))))
    cw, ch = content_size
    s = min((W - 2 * b) / cw, (H - 2 * b) / ch)
    if s <= 0:
        raise ValueError(f"display {display} too small for a {b}px ring")
    return int(cw * s), int(ch * s), b


def ring_geometry(display: tuple[int, int], content_px: tuple[int, int], ring_px: int,
                  tag_frac: float = 0.8) -> RingGeometry:
    W, H = display
    CW, CH = content_px
    b = ring_px
    x0, y0 = (W - CW) // 2, (H - CH) // 2
    X0, Y0, X1, Y1 = x0 - b, y0 - b, x0 + CW + b, y0 + CH + b
    if X0 < 0 or Y0 < 0 or X1 > W or Y1 > H:
        raise ValueError("ring does not fit on the display")
    t = int(round(tag_frac * b))
    pad = (b - t) // 2
    slots = [TagSlot("corner", 0, X0 + pad, Y0 + pad, t), TagSlot("corner", 1, X1 - pad - t, Y0 + pad, t),
             TagSlot("corner", 2, X1 - pad - t, Y1 - pad - t, t), TagSlot("corner", 3, X0 + pad, Y1 - pad - t, t)]
    third = (X1 - X0) / 3
    ymid = int(round((Y0 + Y1) / 2 - t / 2))
    for k, (cx, y) in enumerate([(X0 + third, Y0 + pad), (X0 + third, Y1 - pad - t)]):
        slots.append(TagSlot("hi", k, int(round(cx - t / 2)), y, t))
    slots.append(TagSlot("hi", 2, X0 + pad, ymid, t))
    for k, (cx, y) in enumerate([(X0 + 2 * third, Y0 + pad), (X0 + 2 * third, Y1 - pad - t)]):
        slots.append(TagSlot("lo", k, int(round(cx - t / 2)), y, t))
    slots.append(TagSlot("lo", 2, X1 - pad - t, ymid, t))
    return RingGeometry((W, H), (x0, y0, x0 + CW, y0 + CH), (X0, Y0, X1, Y1), b, t, tuple(slots))


def draw_ring(slide: np.ndarray, geom: RingGeometry, code: int, ring_level: int = 255) -> None:
    """Paint the white ring and all 10 tags onto ``slide`` (BGR, display size) in place."""
    D = get_dictionary()
    X0, Y0, X1, Y1 = geom.ring_rect
    x0, y0, x1, y1 = geom.content_rect
    ring = np.zeros(slide.shape[:2], bool)
    ring[Y0:Y1, X0:X1] = True
    ring[y0:y1, x0:x1] = False
    slide[ring] = ring_level
    hi, lo = encode_code(code)
    for s in geom.slots:
        tid = CORNER_IDS[s.index] if s.role == "corner" else (hi if s.role == "hi" else lo)
        m = cv2.aruco.generateImageMarker(D, tid, s.size)
        slide[s.y:s.y + s.size, s.x:s.x + s.size] = m[:, :, None]


# ------------------------------------------------------------------------- detection
@dataclass(eq=False)
class DetectedTag:
    tag_id: int
    corners: np.ndarray  # (4, 2) image coordinates, marker order TL, TR, BR, BL


class TagDetector:
    """AprilTag 36h11 detection with optional downscaling for large frames.

    Corners are refined with the CONTOUR method (most robust to blur in our simulations) and,
    when the frame was downscaled for detection, re-refined at full resolution.
    """

    def __init__(self, max_side: int = 2048, min_perimeter_rate: float = 0.012):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_CONTOUR
        params.minMarkerPerimeterRate = min_perimeter_rate
        self._det = cv2.aruco.ArucoDetector(get_dictionary(), params)
        self.max_side = max_side

    def detect(self, img: np.ndarray) -> list[DetectedTag]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        h, w = gray.shape
        s = min(1.0, self.max_side / max(h, w))
        small = cv2.resize(gray, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else gray
        corners, ids, _ = self._det.detectMarkers(small)
        if ids is None:
            return []
        out = []
        for c, i in zip(corners, ids.ravel().tolist()):
            c = c.reshape(4, 2).astype(np.float64)
            if s < 1:
                c = (c + 0.5) / s - 0.5
                c = _refine_full_res(gray, c, s)
            out.append(DetectedTag(int(i), c))
        return out


def _refine_full_res(gray: np.ndarray, c: np.ndarray, s: float) -> np.ndarray:
    win = max(2, int(round(1.5 / s)))
    pts = c.reshape(-1, 1, 2).astype(np.float32).copy()
    try:
        cv2.cornerSubPix(gray, pts, (win, win), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
    except cv2.error:
        return c
    r = pts.reshape(4, 2).astype(np.float64)
    return r if np.linalg.norm(r - c, axis=1).max() <= 2.0 / s else c


# ------------------------------------------------------------------------- marker fix
@dataclass
class MarkerFix:
    """Slide identity and slide->image homography recovered from the ring tags."""
    code: int | None
    code_status: str                    # ok | missing | conflict
    geometry_status: str                # ok | insufficient | bad_fit
    H: np.ndarray | None = None         # 3x3, slide pixel-centre coords -> image coords
    rms_px: float | None = None
    n_tags: int = 0                     # tags used for geometry (inliers)
    ids: list[int] = field(default_factory=list)
    hull_frac: float = 0.0
    n_stray: int = 0
    digits: dict[str, list[int]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.code_status == "ok" and self.geometry_status == "ok"

    @property
    def has_geometry(self) -> bool:
        return self.geometry_status == "ok" and self.H is not None

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "code_status": self.code_status, "geometry_status": self.geometry_status,
                "H": None if self.H is None else np.round(self.H, 8).tolist(),
                "rms_px": None if self.rms_px is None else round(self.rms_px, 3), "n_tags": self.n_tags,
                "ids": self.ids, "hull_frac": round(self.hull_frac, 4), "n_stray": self.n_stray}


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H, np.float64).T
    return q[:, :2] / q[:, 2:3]


def _homography(src: np.ndarray, dst: np.ndarray, thr: float) -> tuple[np.ndarray | None, np.ndarray | None]:
    if len(src) < 4:
        return None, None
    H, mask = cv2.findHomography(src.astype(np.float64), dst.astype(np.float64), cv2.RANSAC, thr,
                                 maxIters=2000, confidence=0.999)
    return H, (None if mask is None else mask.ravel().astype(bool))


def locate_markers(img_or_tags: np.ndarray | list[DetectedTag], geom: RingGeometry,
                   detector: TagDetector | None = None, image_size: tuple[int, int] | None = None,
                   min_hull_frac: float = 0.25, max_rms_frac: float = 0.0015) -> MarkerFix:
    """Read the slide code and the slide->image homography from one image (or pre-detected tags).

    Geometry is accepted only if the inlier tags cover >= ``min_hull_frac`` of the ring area and the
    reprojection RMS is below ``max(1.5 px, max_rms_frac * image diagonal)``.
    """
    if isinstance(img_or_tags, np.ndarray):
        h, w = img_or_tags.shape[:2]
        tags = (detector or TagDetector()).detect(img_or_tags)
    else:
        tags = img_or_tags
        if image_size is None:
            raise ValueError("image_size required with pre-detected tags")
        w, h = image_size
    diag = float(np.hypot(w, h))
    thr = max(3.0, 0.002 * diag)
    by_role: dict[str, list[DetectedTag]] = {"corner": [], "hi": [], "lo": []}
    n_unknown = 0
    for t in tags:
        r = tag_role(t.tag_id)
        if r is None:
            n_unknown += 1
        else:
            by_role[r].append(t)
    slots = {(s.role, s.index): s for s in geom.slots}
    data_slots = {r: [s for s in geom.slots if s.role == r] for r in ("hi", "lo")}

    # 1. corner tags have known slots; duplicates of a corner id are ambiguous -> drop them
    corner_ids = [t.tag_id for t in by_role["corner"]]
    corners = [t for t in by_role["corner"] if corner_ids.count(t.tag_id) == 1]
    pairs: list[tuple[TagSlot, DetectedTag]] = [(slots[("corner", CORNER_IDS.index(t.tag_id))], t) for t in corners]
    data = by_role["hi"] + by_role["lo"]

    # 2. assign data tags to slots: nearest predicted slot (fast path) or exhaustive search
    assigned: list[tuple[TagSlot, DetectedTag]] = []
    n_stray = n_unknown
    H0 = None
    if len(pairs) >= 2:
        src = np.concatenate([s.corners() for s, _ in pairs]); dst = np.concatenate([t.corners for _, t in pairs])
        H0, _ = _homography(src, dst, thr)
    if H0 is not None:
        # greedy, closest pair first, re-fitting after each assignment (corner-only fits extrapolate
        # poorly across the slide, so far-side tags are matched once nearer ones refine the fit)
        used: set[tuple[str, int]] = set()
        free = list(data)
        Hc = H0
        while free:
            best = None
            for t in free:
                c = t.corners.mean(axis=0)
                size = max(float(np.linalg.norm(t.corners[1] - t.corners[0])), 1.0)
                for s in data_slots[tag_role(t.tag_id)]:
                    if (s.role, s.index) in used:
                        continue
                    d = float(np.linalg.norm(project(Hc, s.center()[None])[0] - c)) / size
                    if best is None or d < best[0]:
                        best = (d, s, t)
            if best is None or best[0] >= 1.5:
                break
            _, s, t = best
            assigned.append((s, t)); used.add((s.role, s.index)); free = [u for u in free if u is not t]
            allp = pairs + assigned
            Hn, _ = _homography(np.concatenate([q.corners() for q, _ in allp]),
                                np.concatenate([u.corners for _, u in allp]), thr)
            Hc = Hn if Hn is not None else Hc
        n_stray += len(free)
    elif data and len(pairs) + len(data) >= 2:
        assigned, n_extra = _search_assignment(pairs, data[:6], data_slots, thr)
        n_stray += n_extra + max(0, len(data) - 6)

    # 3. slide code from the digit copies that are geometrically consistent (or all, w/o geometry)
    digit_src = [t for _, t in assigned] if assigned or H0 is not None else data
    hi = sorted({t.tag_id - HI_OFFSET for t in digit_src if tag_role(t.tag_id) == "hi"})
    lo = sorted({t.tag_id - LO_OFFSET for t in digit_src if tag_role(t.tag_id) == "lo"})
    if len(hi) > 1 or len(lo) > 1:
        code, code_status = None, "conflict"
    elif len(hi) == 1 and len(lo) == 1:
        code, code_status = hi[0] * DIGIT_BASE + lo[0], "ok"
    else:
        code, code_status = None, "missing"

    # 4. final homography from all consistent tags
    fix = MarkerFix(code, code_status, "insufficient", ids=sorted(t.tag_id for t in tags), n_stray=n_stray,
                    digits={"hi": hi, "lo": lo})
    allpairs = pairs + assigned
    if len(allpairs) < 2:
        return fix
    src = np.concatenate([s.corners() for s, _ in allpairs]); dst = np.concatenate([t.corners for _, t in allpairs])
    H, inl = _homography(src, dst, thr)
    if H is None or inl is None or inl.sum() < 8:
        return fix
    res = np.linalg.norm(project(H, src[inl]) - dst[inl], axis=1)
    rms = float(np.sqrt((res ** 2).mean()))
    tag_inl = inl.reshape(-1, 4).all(axis=1)
    hull = cv2.convexHull(src[inl].astype(np.float32))
    X0, Y0, X1, Y1 = geom.ring_rect
    fix.H, fix.rms_px, fix.n_tags = H, rms, int(tag_inl.sum())
    fix.hull_frac = float(cv2.contourArea(hull) / ((X1 - X0) * (Y1 - Y0)))
    ok = fix.hull_frac >= min_hull_frac and rms <= max(1.5, max_rms_frac * diag) and _plausible(H, geom, w, h)
    fix.geometry_status = "ok" if ok else "bad_fit"
    return fix


def _search_assignment(pairs, data, data_slots, thr):
    """Exhaustive slot assignment for <= 6 data tags when fewer than 2 corner tags are visible."""
    options = [data_slots[tag_role(t.tag_id)] for t in data]
    best, best_rms = [], np.inf
    for combo in itertools.product(*options):
        if len({(s.role, s.index) for s in combo}) < len(combo):
            continue
        allp = pairs + list(zip(combo, data))
        src = np.concatenate([s.corners() for s, _ in allp]); dst = np.concatenate([t.corners for _, t in allp])
        H, inl = _homography(src, dst, thr)
        if H is None or inl is None or not inl.all():
            continue
        rms = float(np.sqrt(((project(H, src) - dst) ** 2).sum(1).mean()))
        if rms < best_rms:
            best, best_rms = list(zip(combo, data)), rms
    return best, (len(data) - len(best))


def _plausible(H: np.ndarray, geom: RingGeometry, w: int, h: int) -> bool:
    """Reject degenerate fits: the projected content must be a convex quad of sane size."""
    q = project(H, geom.content_corners()).astype(np.float32)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    area = abs(cv2.contourArea(q))
    return 16.0 <= area <= 25.0 * w * h


# ------------------------------------------------------------------------- derived geometry
def content_quad(H: np.ndarray, geom: RingGeometry) -> np.ndarray:
    """Marker-derived screen quad (TL, TR, BR, BL) of the content in image coordinates."""
    return project(H, geom.content_corners())


def polygon_visible_fraction(poly: np.ndarray, image_size: tuple[int, int]) -> float:
    """Fraction of a convex polygon's area that lies inside the image."""
    w, h = image_size
    frame = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]], np.float32)
    p = np.asarray(poly, np.float32)
    area = abs(cv2.contourArea(p))
    if area <= 0:
        return 0.0
    if not cv2.isContourConvex(p.reshape(-1, 1, 2)):
        return 0.0
    inter, _ = cv2.intersectConvexConvex(p, frame)
    return float(np.clip(inter / area, 0.0, 1.0))
