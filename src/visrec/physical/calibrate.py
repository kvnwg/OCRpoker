"""Capture statistics of physical captures -> calibrated synthetic degradation ranges.

`visrec physical calibrate <dataset>` (development samples only; sealed data is refused):

1. measures, on every development marker sample, statistics localised by the marker homography and
   computed at a common reference scale (image diagonal 2000 px, i.e. 1600x1200): text height,
   screen fraction, perspective (yaw/pitch from PnP, roll), blur from the ring's straight outer edges
   (isotropic part -> defocus, anisotropic part -> motion), relative sharpness of the content,
   exposure (per-channel tone curve fitted against the known render: gain, gamma, white balance),
   clipping, glare (smooth residual brightening), noise and a moire index (band energy in flat regions),
   JPEG quality (quantisation tables) and radial lens distortion (tag corners);
2. renders one broad batch of SIMULATOR captures of a small marker deck, parameters drawn from the
   base config (configs/synth/default.yaml) and therefore known, measured with the same code;
3. gated proposal: a parameter moves only if its statistic identifies it in the batch. Direct ones
   (screen fraction, signed yaw/pitch/roll, JPEG quality, lens k1; |Spearman| >= 0.8) take [P5, P95] of
   the real values, shifted by the measurement's local bias. Indirect ones are fitted on a second batch
   that already uses those ranges: strongly identifiable (Spearman >= 0.8) -> isotonic inverse mapping;
   moderately (>= 0.5) -> the batch sub-range whose statistic is closest to the real one (Kolmogorov-
   Smirnov); effects -> presence threshold with balanced accuracy >= 0.8, prevalence corrected for the
   threshold's error rates (Rogan-Gladen). Known confounders are conditioned on (simulator samples with
   the confounding effect absent; real samples above its presence threshold left out);
   validation: the calibrated config is simulated again; a parameter whose own statistic then matches
   the real data worse than with the base ranges is reverted (and the batch regenerated);
4. writes configs/synth/calibrated_from_<id>.yaml (same schema as default.yaml, which is never
   modified) and a side-by-side report: real vs synthetic(base) vs synthetic(calibrated).

All proposed ranges are measurements on the named development session; the report says so.
"""
from __future__ import annotations

import io
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

from ..data.manifest import Dataset
from ..data.synth.camera import capture
from ..data.synth.generate import sample_frame_params, sample_session_params
from ..geometry.screen import rectify
from ..io.images import load_image
from .holdout import load_holdout
from .markers import TagDetector, content_quad, project

REF_DIAG = 2000.0
ROOT = Path(__file__).resolve().parents[3]
BASE_CONFIG = ROOT / "configs" / "synth" / "default.yaml"
STAT_KEYS = ("text_px", "screen_frac", "view_angle_deg", "yaw_deg", "pitch_deg", "roll_deg", "defocus_px", "motion_px",
             "rel_sharpness", "gain", "gamma", "wb_b", "wb_g", "wb_r", "clip_frac", "glare_max", "glare_area",
             "noise", "moire_peak", "jpeg_quality", "lens_k1")


# ----------------------------------------------------------------------------- measurement helpers
def side_sigmas(gray: np.ndarray, quad: np.ndarray, n_per_side: int = 9) -> list[float | None]:
    """Edge-spread sigma (px) across each side of a bright quad on a darker surround (10-90% rise / 2.563),
    sampled in the middle part of every side. Order: top, right, bottom, left (for a TL,TR,BR,BL quad)."""
    g = gray.astype(np.float32)
    q = np.asarray(quad, np.float64)
    c = q.mean(0)
    out: list[float | None] = []
    for k in range(4):
        a, b = q[k], q[(k + 1) % 4]
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 20:
            out.append(None); continue
        n = np.array([d[1], -d[0]]) / L
        if np.dot(n, (a + b) / 2 - c) < 0:
            n = -n
        half = max(6.0, 0.012 * L)
        ts = np.linspace(-half, half, 41)
        sig = []
        for u in np.linspace(0.42, 0.58, n_per_side):
            p = a + u * d
            xs = (p[0] + ts * n[0]).astype(np.float32)[None]; ys = (p[1] + ts * n[1]).astype(np.float32)[None]
            prof = cv2.remap(g, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
            inside, outside = float(np.median(prof[:8])), float(np.median(prof[-8:]))
            if inside - outside < 20:
                continue
            y = (prof - outside) / (inside - outside)
            hi, lo = np.where(y >= 0.9)[0], np.where(y <= 0.1)[0]
            if not len(hi) or not len(lo):
                continue
            rise = ts[lo.min()] - ts[hi.max()]
            if rise > 0:
                sig.append(rise / 2.563)
        out.append(float(np.median(sig)) if sig else None)
    return out


def _rescale(img: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    h, w = img.shape[:2]
    s = REF_DIAG / math.hypot(w, h)
    size = (max(16, int(round(w * s))), max(16, int(round(h * s))))
    out = cv2.resize(img, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    S = np.array([[s, 0, 0.5 * s - 0.5], [0, s, 0.5 * s - 0.5], [0, 0, 1]], np.float64)
    return out, S @ np.asarray(H, np.float64), s


def _tone_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    """y = (g x)^gamma on flat pixels, fitted in log-log space."""
    m = (x > 0.04) & (x < 0.96) & (y > 0.02) & (y < 0.98)
    if m.sum() < 200 or np.ptp(np.log(x[m])) < 0.3:
        return None
    gam, icpt = np.polyfit(np.log(x[m]), np.log(y[m]), 1)
    if gam <= 0.2 or gam > 3:
        return None
    return float(math.exp(icpt / gam)), float(gam)


def jpeg_quality(src: str | Path | bytes | None) -> float | None:
    """IJG-equivalent quality from a JPEG's luminance quantisation table (None if not a JPEG)."""
    if src is None:
        return None
    try:
        im = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
        q = getattr(im, "quantization", None)
        if not q:
            return None
        tab = np.asarray(q[min(q)], float).reshape(-1)[:64]
    except Exception:
        return None
    std = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float)
    zig = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7,
           14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46,
           53, 60, 61, 54, 47, 55, 62, 63]
    best, bq = np.inf, None
    for ref in (std, std[zig]):   # Pillow reports natural order (13.x); older versions used zig-zag order
        for qq in range(1, 101):
            sc = 5000 / qq if qq < 50 else 200 - 2 * qq
            t = np.clip(np.floor((ref * sc + 50) / 100), 1, 255)
            e = float(np.abs(t - tab).mean())
            if e < best:
                best, bq = e, qq
    return float(bq)


def lens_k1(tags: list[Any], geom: Any, size: tuple[int, int], H: np.ndarray | None = None) -> float | None:
    """Radial k1 (simulator convention) minimising the homography residual of ALL ring-tag corners.
    Corner tags alone sit at nearly one radius, where radial distortion is absorbed by the homography,
    so data tags are matched to their slots with the known homography. None if not identifiable."""
    from .markers import CORNER_IDS, tag_role
    slots = {(s.role, s.index): s for s in geom.slots}
    pts_img, pts_slide = [], []
    used: set[tuple[str, int]] = set()
    for t in tags:
        role = tag_role(t.tag_id)
        if role == "corner":
            sl = slots[("corner", CORNER_IDS.index(t.tag_id))]
        elif role in ("hi", "lo") and H is not None:
            c = t.corners.mean(0)
            size_t = max(float(np.linalg.norm(t.corners[1] - t.corners[0])), 1.0)
            cands = [(float(np.linalg.norm(project(H, x.center()[None])[0] - c)), x) for x in geom.slots if x.role == role]
            d, sl = min(cands, key=lambda z: z[0])
            if d > 0.75 * size_t:
                continue
        else:
            continue
        if (sl.role, sl.index) in used:
            continue
        used.add((sl.role, sl.index))
        pts_img.append(t.corners); pts_slide.append(sl.corners())
    if len(pts_img) < 6:
        return None
    P, S = np.concatenate(pts_img), np.concatenate(pts_slide)
    w, h = size
    c = np.array([(w - 1) / 2, (h - 1) / 2]); rn = math.hypot(w / 2, h / 2)
    r2 = (((P - c) / rn) ** 2).sum(1, keepdims=True)
    if np.ptp(r2) < 0.02:
        return None

    def rms(k: float) -> float:
        U = c + (P - c) * (1 + k * r2)
        Hm, _ = cv2.findHomography(S, U, 0)
        return np.inf if Hm is None else float(np.sqrt(((project(Hm, S) - U) ** 2).sum(1).mean()))
    ks_ = np.linspace(-0.15, 0.15, 31)
    e = np.array([rms(k) for k in ks_])
    i = int(np.argmin(e))
    if i in (0, len(ks_) - 1) or e.max() - e[i] < 0.05:   # at the bound or a flat curve: not identifiable
        return None
    a, b, cc = e[i - 1], e[i], e[i + 1]
    den = a - 2 * b + cc
    return float(ks_[i] + (0.5 * (a - cc) / den * (ks_[1] - ks_[0]) if den > 0 else 0.0))


def measure(img: np.ndarray, H: np.ndarray, geom: Any, render: np.ndarray, ink_boxes: dict[str, Any],
            f35: float | None = None, jpeg_src: Any = None, tags: list[Any] | None = None) -> dict[str, Any]:
    """Capture statistics of one marker photo/frame (see module docstring), at the reference scale."""
    from .ingest import measure_pose
    full_size = (img.shape[1], img.shape[0])
    img_r, Hr, s = _rescale(img, H)
    h, w = img_r.shape[:2]
    gray = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
    W, Hd = geom.display
    disp = project(Hr, np.array([[-0.5, -0.5], [W - 0.5, -0.5], [W - 0.5, Hd - 0.5], [-0.5, Hd - 0.5]]))
    out: dict[str, Any] = {"scale": round(s, 4), "image_size": list(full_size)}
    out["screen_frac"] = float(0.5 * (np.linalg.norm(disp[1] - disp[0]) + np.linalg.norm(disp[2] - disp[3])) / w)
    pose = measure_pose(Hr, geom, (w, h), f35, None)
    pnp = pose.get("method") == "pnp"
    for k in ("view_angle_deg", "yaw_deg", "pitch_deg", "roll_deg"):
        out[k] = float(pose[k]) if pnp else None
    hs = []
    for b in ink_boxes.values():
        poly = project(Hr, geom.content_box_to_slide(tuple(b)))
        hs.append(0.5 * (np.linalg.norm(poly[3] - poly[0]) + np.linalg.norm(poly[2] - poly[1])))
    out["text_px"] = float(np.median(hs)) if hs else None
    sig = side_sigmas(gray, project(Hr, geom.ring_edges())) if geom.ring_px else [None] * 4
    sy = [x for x in (sig[0], sig[2]) if x is not None]
    sx = [x for x in (sig[1], sig[3]) if x is not None]
    if sx and sy:
        a, b = float(np.median(sx)), float(np.median(sy))
        out["defocus_px"] = min(a, b)
        out["motion_px"] = math.sqrt(max(0.0, max(a, b) ** 2 - min(a, b) ** 2))
    else:
        out["defocus_px"] = out["motion_px"] = None
    # content rectified at a fixed width vs the known render
    CW, CH = render.shape[1], render.shape[0]
    size = (640, max(16, int(round(640 * CH / CW))))
    quad = content_quad(Hr, geom)
    rect = rectify(img_r, quad, *size).astype(np.float32) / 255.0
    ref = cv2.resize(render, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    lap = lambda z: float(cv2.Laplacian(cv2.cvtColor((z * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    out["rel_sharpness"] = lap(rect) / max(lap(ref), 1e-6)
    rg = cv2.cvtColor((ref * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad = cv2.magnitude(cv2.Sobel(rg, cv2.CV_32F, 1, 0), cv2.Sobel(rg, cv2.CV_32F, 0, 1))
    flat = cv2.erode((grad < 2.0).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=2) > 0
    fits = [_tone_fit(ref[:, :, c][flat], rect[:, :, c][flat]) for c in range(3)]
    if all(f is not None for f in fits):
        gains = np.array([f[0] for f in fits]); gam = float(np.median([f[1] for f in fits]))
        out["gain"], out["gamma"] = float(gains.mean()), gam
        out["wb_b"], out["wb_g"], out["wb_r"] = (gains / gains.mean()).tolist()
        pred = np.clip(ref * gains[None, None, :], 0, 1) ** gam
        resid = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY) - cv2.cvtColor(pred.astype(np.float32), cv2.COLOR_BGR2GRAY)
        sm = cv2.GaussianBlur(resid, (0, 0), 0.03 * size[0])
        out["glare_max"], out["glare_area"] = float(max(0.0, sm.max())), float((sm > 0.08).mean())
    else:
        for k in ("gain", "gamma", "wb_b", "wb_g", "wb_r", "glare_max", "glare_area"):
            out[k] = None
    out["clip_frac"] = float(((rect.max(2) >= 250 / 255) & (ref.max(2) < 235 / 255)).mean())
    # noise and moire: content rectified at (about) its native size in the rescaled image, flat regions only
    cw = int(np.clip(0.5 * (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])), 64, 2400))
    ch = max(16, int(round(cw * CH / CW)))
    nat = cv2.cvtColor(rectify(img_r, quad, cw, ch), cv2.COLOR_BGR2GRAY).astype(np.float32)
    refn = cv2.cvtColor(cv2.resize(render, (cw, ch), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gn = cv2.magnitude(cv2.Sobel(refn, cv2.CV_32F, 1, 0), cv2.Sobel(refn, cv2.CV_32F, 0, 1))
    m = cv2.erode((gn < 2).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=6).astype(np.float32)
    if m.sum() > 500:
        res = (nat - cv2.GaussianBlur(nat, (0, 0), 3.0)) * m
        out["noise"] = float(1.4826 * np.median(np.abs(res[m > 0] - np.median(res[m > 0]))))
        win = np.outer(np.hanning(ch), np.hanning(cw)).astype(np.float32)
        P = np.abs(np.fft.fftshift(np.fft.fft2(res * win))) ** 2
        yy, xx = np.mgrid[-(ch // 2):ch - ch // 2, -(cw // 2):cw - cw // 2]
        fr = np.sqrt((xx / cw) ** 2 + (yy / ch) ** 2)
        band = (fr > 1 / 24) & (fr < 1 / 2.5)
        out["moire_peak"] = float(np.percentile(P[band], 99.9) / max(float(np.median(P[band])), 1e-9))
    else:
        out["noise"] = out["moire_peak"] = None
    out["jpeg_quality"] = jpeg_quality(jpeg_src)
    out["lens_k1"] = lens_k1(tags, geom, full_size, H) if tags else None
    return out


# ----------------------------------------------------------------------------- real samples
def measure_dataset(ds: Dataset, deck: dict[str, Any], media: str = "all", allow_test: bool = False,
                    detector: TagDetector | None = None) -> list[dict[str, Any]]:
    holdout = load_holdout()
    splits = json.loads((ds.root / "splits.json").read_text())["splits"]
    allowed = set(splits.get("train", [])) | set(splits.get("val", []))
    if allow_test:
        allowed |= set(splits.get("test_id", [])) | set(splits.get("test_ood", []))
    det = detector or TagDetector()
    cands = []
    for s in sorted(ds.samples, key=lambda x: x.sample_id):
        cap = s.capture or {}
        slide = cap.get("slide") or {}
        if s.sample_id not in allowed or slide.get("kind") != "marker" or not (cap.get("gt") or {}).get("H"):
            continue
        if not allow_test and holdout.is_heldout(cap.get("capture_session"), s.interface_family):
            continue          # belt and braces: sealed data never calibrates anything
        kind = (cap.get("media") or {}).get("kind")
        if media != "all" and kind != {"photo": "still", "video": "video"}[media]:
            continue
        cands.append((s, kind))
    stills = [c for c in cands if c[1] == "still"]
    frames = [c for c in cands if c[1] == "video"]
    if stills and len(frames) > len(stills):   # balance the media: video frames evenly subsampled
        keep = {int(round(i)) for i in np.linspace(0, len(frames) - 1, len(stills))}
        cands = stills + [f for i, f in enumerate(frames) if i in keep]
    rows = []
    for s, kind in cands:
        cap = s.capture or {}
        slide = cap.get("slide") or {}
        img = ds.load(s)
        dslide = deck["_by_code"][slide["code"]]
        geom = deck["_geom"][s.interface_family]
        render = load_image(Path(deck["_dir"]) / dslide["content_image"])
        f35 = (cap.get("exif") or {}).get("focal_35mm")
        if f35 is None and (cap.get("pose") or {}).get("focal_px"):
            fpx = cap["pose"]["focal_px"]
            f35 = fpx * 43.2666 / math.hypot(img.shape[1], img.shape[0])
        jsrc = (ds.root / s.image if s.image and Path(s.image).suffix.lower() in (".jpg", ".jpeg")
                and not (cap.get("media") or {}).get("converted_from") else None)   # HEIC: tables are sips'
        st = measure(img, np.asarray(cap["gt"]["H"]), geom, render, dslide["ink_boxes"], f35, jsrc, det.detect(img))
        st.update({"sample_id": s.sample_id, "media": kind, "family": s.interface_family})
        rows.append(st)
    return rows


# ----------------------------------------------------------------------------- synthetic samples
def _cal_deck(tmp: Path, n_slides: int) -> dict[str, Any]:
    from .deck import KitConfig, build_deck, load_deck
    h = load_holdout()
    kit = KitConfig.load()
    fams = h.dev_families[: max(2, min(len(h.dev_families), n_slides))]
    build_deck(kit, "S1", (1600, 900), tmp / "caldeck", families_subset=fams,
               overrides={"blocks": ["mid_frontal"], "slides_per_family": 1})
    return load_deck(tmp / "caldeck")


def synth_samples(cam: dict[str, Any], n: int, seed: int, deck: dict[str, Any],
                  out_size: tuple[int, int] | None = None, detector: TagDetector | None = None) -> list[dict[str, Any]]:
    """Simulator captures of marker slides with parameters drawn from ``cam``; measured like real ones."""
    from .ingest import identify
    det = detector or TagDetector()
    slides = [s for s in deck["slides"] if s["kind"] == "marker"]
    imgs = {s["code"]: load_image(Path(deck["_dir"]) / s["image"]) for s in slides}
    renders = {s["code"]: load_image(Path(deck["_dir"]) / s["content_image"]) for s in slides}
    rows = []
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        sl = slides[i % len(slides)]
        base = sample_session_params(cam, rng)
        p = sample_frame_params(base, cam, rng)
        p.occluder = None                      # occlusion is not calibrated (not measurable)
        if out_size is not None:
            p.out_size = tuple(out_size)
        cap = capture(imgs[sl["code"]], {}, p, rng)
        ok, buf = cv2.imencode(".jpg", cap.image, [cv2.IMWRITE_JPEG_QUALITY, int(p.jpeg_quality)])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        tags = det.detect(img)
        fix, slide = identify(tags, (img.shape[1], img.shape[0]), deck)
        if not fix.has_geometry or slide is None or slide["code"] != sl["code"]:
            continue
        hfov = p.hfov_deg
        f_px = (p.out_size[0] / 2) / math.tan(math.radians(hfov) / 2)
        f35 = f_px * 43.2666 / math.hypot(*p.out_size)
        st = measure(img, fix.H, deck["_geom"][sl["family"]], renders[sl["code"]], sl["ink_boxes"], f35, buf.tobytes(), tags)
        k = REF_DIAG / math.hypot(*p.out_size)
        st["true"] = {"screen_frac": p.screen_frac, "yaw_deg": p.yaw, "pitch_deg": p.pitch,
                      "roll_deg": p.roll, "motion_px": p.motion_len * k, "defocus_px": p.defocus * k,
                      "gain": p.gain, "gamma": p.gamma, "wb_b": p.wb[0], "wb_g": p.wb[1], "wb_r": p.wb[2],
                      "noise": p.noise_sigma, "moire_peak": p.moire, "glare_max": max([g["intensity"] for g in p.glare] or [0.0]),
                      "jpeg_quality": p.jpeg_quality, "lens_k1": p.lens_k1}
        st["media"] = "synthetic"
        rows.append(st)
    return rows


# ----------------------------------------------------------------------------- fitting
def _rank(a: np.ndarray) -> np.ndarray:
    r = np.empty(len(a)); r[np.argsort(a, kind="mergesort")] = np.arange(len(a))
    return r


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 5 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(_rank(np.asarray(x)), _rank(np.asarray(y)))[0, 1])


# DIRECT parameters are measured in their own units: their range is taken from the real measurements,
# provided the broad simulator batch confirms that the measurement tracks the parameter (|Spearman| >= 0.8;
# a negative correlation means the angle conventions differ in sign), then corrected for the measurement's
# local bias (median measured - true on the fit batch, which already uses these ranges).
DIRECT = {"screen_frac": ("screen_frac", "level"), "yaw": ("yaw_deg", "signed"), "pitch": ("pitch_deg", "signed"),
          "roll": ("roll_deg", "signed"), "jpeg_quality": ("jpeg_quality", "exact"), "lens_k1": ("lens_k1", "level")}
# INDIRECT parameters are seen through a proxy statistic: they are fitted on a simulator batch that already
# uses the real geometry/JPEG ranges. Order matters: confounders come before what they confound.
PARAMS = {"moire": ("moire_peak", "effect"), "glare": ("glare_max", "effect"), "motion": ("motion_px", "effect"),
          "defocus": ("defocus_px", "effect"), "noise_sigma": ("noise", "level"), "gain": ("gain", "level"),
          "gamma": ("gamma", "level")}
TRUE_KEY = {"screen_frac": "screen_frac", "yaw": "yaw_deg", "pitch": "pitch_deg", "roll": "roll_deg",
            "gain": "gain", "gamma": "gamma", "noise_sigma": "noise", "jpeg_quality": "jpeg_quality",
            "lens_k1": "lens_k1", "moire": "moire_peak", "glare": "glare_max", "motion": "motion_px",
            "defocus": "defocus_px"}
EFFECT_ON = {"moire": 0.05, "glare": 0.05, "motion": 1.0, "defocus": 0.5}   # in the synthetic parameter's units
EFFECT_KEY = {"moire": "strength", "glare": "intensity", "motion": "length", "defocus": "radius"}
# confounders: the simulator subset is restricted to "effect absent" (known true parameters), greedily while
# enough samples remain; real samples above a calibrated presence threshold are left out of the statistic
CONDITION_ON = {"moire": [], "glare": ["moire"], "motion": ["defocus", "moire"], "defocus": ["motion", "moire"],
                "noise_sigma": ["moire", "motion", "defocus", "glare"], "gain": ["glare", "moire"],
                "gamma": ["glare", "moire"]}
STRONG, MODERATE, BALANCED = 0.8, 0.5, 0.8
MIN_SUBSET = 8


def _pct(v: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(v, float), q))


def ks_weighted(real: np.ndarray, vals: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(vals)
    v, cw = vals[o], np.cumsum(w[o]) / w.sum()
    grid = np.concatenate([real, v])
    F_syn = np.concatenate([[0.0], cw])[np.searchsorted(v, grid, "right")]
    F_real = np.searchsorted(np.sort(real), grid, "right") / len(real)
    return float(np.max(np.abs(F_syn - F_real)))


def _tp(r: dict[str, Any], par: str) -> float:
    return float(r["true"][TRUE_KEY[par]])


def _isotonic(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool-adjacent-violators (increasing); knots for np.interp."""
    o = np.argsort(x)
    xs, blocks = x[o], []
    for v in y[o]:
        blocks.append([float(v), 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, n2 = blocks.pop(); v1, n1 = blocks.pop()
            blocks.append([(v1 * n1 + v2 * n2) / (n1 + n2), n1 + n2])
    return xs, np.concatenate([[v] * int(n) for v, n in blocks])


def _presence(sv: np.ndarray, on: np.ndarray) -> tuple[float, float | None]:
    best, thr = -1.0, None
    for t in np.unique(np.percentile(sv, np.linspace(2, 98, 49))):
        pred = sv > t
        bal = 0.5 * ((pred & on).sum() / max(on.sum(), 1) + (~pred & ~on).sum() / max((~on).sum(), 1))
        if bal > best:
            best, thr = float(bal), float(t)
    return best, thr


def _sign(info: dict[str, Any]) -> float:
    return -1.0 if (info.get("spearman") or 0.0) < 0 else 1.0


def propose_direct(real: list[dict[str, Any]], broad: list[dict[str, Any]], base_cam: dict[str, Any],
                   skip: set[str] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Direct parameters: [P5, P95] of the real measurements, used only if the measurement tracks the
    parameter on the broad simulator batch (|Spearman| >= 0.8; sign-flipped if the conventions differ)."""
    cam = json.loads(json.dumps(base_cam))
    notes: dict[str, Any] = {}
    for par, (stat, kind) in DIRECT.items():
        rv = [r[stat] for r in real if r.get(stat) is not None]
        pairs = [(r[stat], _tp(r, par)) for r in broad if r.get(stat) is not None]
        rho = spearman([a for a, _ in pairs], [b for _, b in pairs]) if len(pairs) >= 10 else None
        info = {"statistic": stat, "base": base_cam.get(par), "n_real": len(rv), "n_synthetic": len(pairs),
                "spearman": None if rho is None else round(rho, 3)}
        notes[par] = info
        ok = rho is not None and (rho >= STRONG or (kind == "signed" and rho <= -STRONG))
        if skip and par in skip:
            info["decision"] = "kept base range (reverted: calibrated synthetic matched the real statistic worse)"
        elif len(rv) < 5 or not ok:
            info["decision"] = "kept base range (measurement does not track the parameter, or too few samples)"
        else:
            sv = [_sign(info) * v for v in rv]
            lo, hi = _pct(sv, 5), _pct(sv, 95)
            if kind == "exact":              # JPEG tables: exact; the generator floors, [q, q + 1) generates q
                cam[par] = [int(round(lo)), int(round(hi)) + 1]
            else:
                cam[par] = [round(lo, 4), round(max(hi, lo + 1e-4), 4)]
            info.update({"decision": "measured directly: [P5, P95] of the real values", "proposed": cam[par]})
    return cam, notes


def debias_direct(cam: dict[str, Any], notes: dict[str, Any], fit: list[dict[str, Any]]) -> None:
    """Shift each proposed direct range by the measurement's local bias, median(measured - true) on the fit
    batch (simulated with these ranges), when that bias exceeds twice its standard error."""
    for par, (stat, kind) in DIRECT.items():
        info = notes.get(par) or {}
        if kind == "exact" or info.get("proposed") is None:
            continue
        res = np.asarray([_sign(info) * r[stat] - _tp(r, par) for r in fit if r.get(stat) is not None], float)
        if len(res) < 3 * MIN_SUBSET:
            continue
        bias = float(np.median(res))
        se = 1.2533 * 1.4826 * float(np.median(np.abs(res - bias))) / math.sqrt(len(res))
        info.update({"measurement_bias": round(bias, 5), "measurement_bias_se": round(se, 5)})
        if abs(bias) > 2 * se:
            lo, hi = cam[par]
            cam[par] = [round(lo - bias, 4), round(hi - bias, 4)]
            info["proposed"] = cam[par]
            info["decision"] += "; shifted by the measurement bias"


def propose(real: list[dict[str, Any]], fit: list[dict[str, Any]], base_cam: dict[str, Any],
            skip: set[str] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Gated hybrid: only identifiable parameters move. Strong (Spearman >= 0.8): inverse isotonic mapping,
    [P5, P95] of mapped real values. Moderate (>= 0.5): sub-range of the simulator batch whose statistic is
    closest to the real one (KS), accepted if KS improves by >= 0.05. Effects: presence threshold with
    balanced accuracy >= 0.8 gives p; strength as above. Otherwise the base range is kept."""
    cam = json.loads(json.dumps(base_cam))
    notes: dict[str, Any] = {}
    effect_thr: dict[str, float] = {}
    chosen: dict[str, Any] = {}
    for par, (stat, kind) in PARAMS.items():
        info: dict[str, Any] = {"statistic": stat, "base": base_cam.get(par)}
        notes[par] = info
        if skip and par in skip:
            info["decision"] = "kept base range (reverted: calibrated synthetic matched the real statistic worse)"
            continue
        sub, used = fit, []
        rsub = real
        for c in CONDITION_ON.get(par, []):
            cand = [r for r in sub if _tp(r, c) <= EFFECT_ON[c]]
            if len(cand) < 3 * MIN_SUBSET:
                continue
            sub, used = cand, used + [c]
            if c in effect_thr:   # real samples showing that effect are not used for this parameter
                rsub = [r for r in rsub if r.get(PARAMS[c][0]) is None or r[PARAMS[c][0]] <= effect_thr[c]]
        info["conditioned_on"] = used
        rv = np.asarray([r[stat] for r in rsub if r.get(stat) is not None], float)
        pairs = [(r[stat], _tp(r, par)) for r in sub if r.get(stat) is not None]
        info.update({"n_real": int(len(rv)), "n_synthetic": len(pairs)})
        if len(rv) < 5 or len(pairs) < 3 * MIN_SUBSET:
            info["decision"] = "kept base range (too few samples)"; continue
        sv, tv = np.asarray([a for a, _ in pairs]), np.asarray([b for _, b in pairs])
        if kind == "effect":
            on = tv > EFFECT_ON[par]
            if on.sum() < MIN_SUBSET or (~on).sum() < MIN_SUBSET:
                info["decision"] = "kept base range (simulator batch lacks presence/absence samples)"; continue
            bal, thr = _presence(sv, on)
            info.update({"balanced_accuracy": round(bal, 3), "presence_threshold": round(thr, 4)})
            if bal < BALANCED:
                info["decision"] = "kept base range (presence not identifiable from captures)"; continue
            effect_thr[par] = thr
            # observed fraction above the threshold, corrected for the classifier's error rates on the
            # simulator batch (Rogan-Gladen): p = (q - FPR) / (TPR - FPR)
            tpr, fpr, q = float(np.mean(sv[on] > thr)), float(np.mean(sv[~on] > thr)), float(np.mean(rv > thr))
            pc = float(np.clip((q - fpr) / (tpr - fpr), 0.0, 1.0)) if tpr - fpr > 0.2 else q
            info.update({"fraction_above_threshold": round(q, 3), "tpr": round(tpr, 3), "fpr": round(fpr, 3)})
            cam[par]["p"] = round(pc, 3)
            present = rv[rv > thr]
            rho = spearman(list(sv[on]), list(tv[on]))
            info["spearman_strength"] = None if rho is None else round(rho, 3)
            key = EFFECT_KEY[par]
            if rho is not None and rho >= MODERATE and len(present) >= 3:
                kx, ky = _isotonic(sv[on], tv[on])
                est = np.interp(present, kx, ky)
                cam[par][key] = [round(_pct(est, 5), 3), round(max(_pct(est, 95), _pct(est, 5) + 1e-3), 3)]
                info["decision"] = f"p = fraction of real samples above the presence threshold; {key} = [P5, P95] mapped"
            else:
                info["decision"] = f"p = fraction above the presence threshold; {key} kept (not identifiable or no presence)"
            chosen[par] = True
            info["proposed"] = cam[par]
            continue
        rho = spearman(list(sv), list(tv))
        info["spearman"] = None if rho is None else round(rho, 3)
        if rho is None or rho < MODERATE:
            info["decision"] = "kept base range (statistic does not identify the parameter)"; continue
        if rho >= STRONG:
            kx, ky = _isotonic(sv, tv)
            est = np.interp(rv, kx, ky)
            info["clamped_frac"] = round(float(np.mean((rv < kx[0]) | (rv > kx[-1]))), 3)
            lo, hi = _pct(est, 5), _pct(est, 95)
            info["decision"] = "strongly identifiable: [P5, P95] of real values mapped by isotonic regression"
        else:
            ks_base = ks_weighted(rv, sv, np.ones(len(sv)))
            best = (ks_base, None)
            qs = np.unique(np.quantile(tv, np.linspace(0, 1, 13)))
            for a in qs:
                for b in qs:
                    m = (tv >= a) & (tv <= b)
                    if b > a and m.sum() >= MIN_SUBSET:
                        k = ks_weighted(rv, sv[m], np.ones(int(m.sum())))
                        if k < best[0] - 1e-9:
                            best = (k, (float(a), float(b)))
            info.update({"ks_base": round(ks_base, 3), "ks_matched": round(best[0], 3)})
            if best[1] is None or ks_base - best[0] < 0.05:
                info["decision"] = "kept base range (moderately identifiable; no sub-range matches better)"; continue
            lo, hi = best[1]
            info["decision"] = "moderately identifiable: simulator sub-range closest to the real statistic (KS)"
        cam[par] = [round(lo, 4), round(max(hi, lo + 1e-3), 4)]
        chosen[par] = cam[par]
        info["proposed"] = cam[par]
    wb = [v for r in real for v in (r.get("wb_b"), r.get("wb_g"), r.get("wb_r")) if v is not None]
    if len(wb) >= 15 and not (skip and "wb" in skip):
        cam["wb"] = [round(_pct(wb, 5), 3), round(_pct(wb, 95), 3)]
        notes["wb"] = {"statistic": "wb_b/g/r", "n_real": len(wb) // 3, "base": base_cam.get("wb"),
                       "decision": "[P5, P95] of per-channel gains measured against the known render", "proposed": cam["wb"]}
    return cam, notes


# ----------------------------------------------------------------------------- comparison + main
def ks(a: list[float], b: list[float]) -> float | None:
    a = np.sort(np.asarray([x for x in a if x is not None], float)); b = np.sort(np.asarray([x for x in b if x is not None], float))
    if len(a) < 3 or len(b) < 3:
        return None
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, "right") / len(a) - np.searchsorted(b, grid, "right") / len(b))))


def _q(v: list[Any]) -> dict[str, Any]:
    v = [x for x in v if x is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "p5": round(_pct(v, 5), 4), "p50": round(_pct(v, 50), 4), "p95": round(_pct(v, 95), 4)}


def calibrate(dataset_dir: str | Path, out_config: str | Path, report_dir: str | Path, deck_dir: str | Path | None = None,
              base_config: str | Path = BASE_CONFIG, n_synth: int = 80, seed: int = 0, media: str = "auto") -> dict[str, Any]:
    """media: "auto" fits on the still photos when there are any (the generator simulates still JPEG
    captures, not video codecs or rescaling; video frames are measured and reported for information),
    otherwise on the video frames; "photo" / "video" / "all" force the choice."""
    out_config = Path(out_config)
    if out_config.resolve() == Path(base_config).resolve() or out_config.name == "default.yaml":
        raise ValueError("refusing to overwrite the base synthetic config (default.yaml stays unchanged)")
    from .deck import load_deck
    root = Path(dataset_dir)
    ds = Dataset(root)
    ingest = json.loads((root / "ingest_report.json").read_text())
    splits = json.loads((root / "splits.json").read_text())
    if (splits.get("holdout") or {}).get("seal_sha256") != load_holdout().seal_sha256:
        raise RuntimeError("dataset was not split under the current seal (run `visrec physical split`)")
    deck = load_deck(deck_dir or ingest["deck"]["dir"])
    measured = measure_dataset(ds, deck, "all" if media == "auto" else media)
    stills = [r for r in measured if r["media"] == "still"]
    real = (stills or measured) if media == "auto" else measured
    fitted_on = ({"still"} if media == "auto" and stills else {r["media"] for r in measured}) or {"none"}
    if len(real) < 5:
        raise ValueError(f"only {len(real)} development marker samples: a held-out session or a failed ingest? "
                         "Calibration uses development data only.")
    base = yaml.safe_load(Path(base_config).read_text())
    aspects = sorted({round(r["image_size"][0] / r["image_size"][1], 2) for r in real})
    ref_sizes = [[int(round(REF_DIAG * a / math.hypot(a, 1) / 16) * 16), int(round(REF_DIAG / math.hypot(a, 1) / 16) * 16)]
                 for a in aspects]
    with tempfile.TemporaryDirectory() as td:
        cdeck = _cal_deck(Path(td), 8)
        det = TagDetector()
        # 1. broad batch (the base config as is): side-by-side reference + validity of direct measurements
        syn_base = synth_samples(base["camera"], n_synth, seed + 1, cdeck, detector=det)

        def build(skip: set[str]) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
            cam_d, notes_d = propose_direct(real, syn_base, base["camera"], skip)
            cam_d["out_sizes"] = ref_sizes
            # 2. fit batch: real geometry/JPEG ranges, indirect parameters broad
            fit_ = synth_samples(cam_d, 2 * n_synth, seed, cdeck, detector=det)
            debias_direct(cam_d, notes_d, fit_)
            cam_i, notes_i = propose(real, fit_, cam_d, skip)
            cam_i["out_sizes"] = ref_sizes
            return cam_i, {**notes_d, **notes_i}, fit_

        cam, notes, fit = build(set())
        syn_cal = synth_samples(cam, n_synth, seed + 2, cdeck, detector=det)
        # 3. validation: a parameter whose own statistic matches the real data worse than with the base
        # ranges is reverted, and everything downstream is refitted so the report stays consistent
        stat_of = {**{k: v[0] for k, v in DIRECT.items()}, **{k: v[0] for k, v in PARAMS.items()}}
        worse = set()
        for par, n in notes.items():
            if n.get("proposed") is None or par == "wb":
                continue
            kb = ks([r.get(stat_of[par]) for r in real], [r.get(stat_of[par]) for r in syn_base])
            kc = ks([r.get(stat_of[par]) for r in real], [r.get(stat_of[par]) for r in syn_cal])
            n["validation_ks_base"], n["validation_ks_calibrated"] = _r(kb), _r(kc)
            if kb is not None and kc is not None and kc > kb + 0.05:
                worse.add(par)
        if worse:
            first = notes
            cam, notes, fit = build(worse)
            for par in worse:
                notes[par].update({k: first[par].get(k) for k in ("validation_ks_base", "validation_ks_calibrated")})
            syn_cal = synth_samples(cam, n_synth, seed + 2, cdeck, detector=det)
    uid = ingest.get("uid")
    cfg = dict(base)
    cfg["camera"] = cam
    cfg["calibration"] = {"source_dataset": str(root), "source_uid": uid, "session": ingest.get("session"),
                          "simulated_source": bool(ingest.get("simulated")), "n_real_samples": len(real), "media": media,
                          "fitted_on": sorted(fitted_on),
                          "base_config": str(Path(base_config).name), "reference_diagonal_px": REF_DIAG,
                          "note": "pixel-scale ranges (motion length, defocus radius) refer to images of this diagonal; "
                                  "see the calibration report for identifiability"}
    out_config.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# Synthetic camera ranges calibrated from physical session {uid} "
              f"({'SIMULATED source: test only' if ingest.get('simulated') else 'development data only'}).\n"
              f"# Written by `visrec physical calibrate`; default.yaml is unchanged. Review the report before use.\n")
    out_config.write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    comp = {k: {"real": _q([r.get(k) for r in real]), "synthetic_base": _q([r.get(k) for r in syn_base]),
                "synthetic_calibrated": _q([r.get(k) for r in syn_cal]),
                "ks_real_vs_base": _r(ks([r.get(k) for r in real], [r.get(k) for r in syn_base])),
                "ks_real_vs_calibrated": _r(ks([r.get(k) for r in real], [r.get(k) for r in syn_cal]))}
            for k in STAT_KEYS}
    by_media = {m: {k: _q([r.get(k) for r in measured if r["media"] == m]) for k in STAT_KEYS}
                for m in sorted({r["media"] for r in measured})}
    rep = {"uid": uid, "simulated_source": bool(ingest.get("simulated")), "n_real": len(real), "n_fit": len(fit),
           "fitted_on": sorted(fitted_on), "n_measured": len(measured),
           "n_synthetic_base": len(syn_base), "n_synthetic_calibrated": len(syn_cal), "config": str(out_config),
           "parameters": notes, "statistics": comp, "real_by_media": by_media}
    rd = Path(report_dir)
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "calibration.json").write_text(json.dumps(rep, indent=1, default=str))
    (rd / "calibration.md").write_text(calibration_markdown(rep))
    return rep


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


def calibration_markdown(rep: dict[str, Any]) -> str:
    L = [f"# Capture-statistics calibration from {rep['uid']}", "",
         ("> SIMULATED source: this exercises the calibration code only." if rep["simulated_source"] else
          "Measured on the development samples of this physical session; sealed data never enters calibration."),
         "", f"Real samples used for fitting: {rep['n_real']} ({' + '.join(rep['fitted_on'])}; {rep['n_measured']} measured) "
         f"· simulator samples: fit {rep['n_fit']}, base {rep['n_synthetic_base']}, "
         f"calibrated {rep['n_synthetic_calibrated']} · proposed config: `{rep['config']}` (default.yaml unchanged).", "",
         *(["Video frames are reported below for information only: the generator simulates still JPEG captures, "
            "not video compression or rescaling.", ""] if rep["fitted_on"] == ["still"] and "video" in rep["real_by_media"]
           else []),
         "## Proposed parameters", "",
         "| parameter | base | proposed | identifiability | validation KS base → calibrated | conditioned on | decision |",
         "|---|---|---|---|---|---|---|"]
    for par, n in rep["parameters"].items():
        ident = (f"Spearman {n['spearman']}" if n.get("spearman") is not None else
                 f"balanced acc. {n['balanced_accuracy']}" if n.get("balanced_accuracy") is not None else "")
        val = (f"{n.get('validation_ks_base')} → {n.get('validation_ks_calibrated')}"
               if n.get("validation_ks_base") is not None else "")
        L.append(f"| {par} | {n.get('base')} | {n.get('proposed', '(base)')} | {ident} | {val} | "
                 f"{', '.join(n.get('conditioned_on') or [])} | {n.get('decision')} |")
    L += ["", "## Real vs synthetic distributions (P5 / P50 / P95; KS = Kolmogorov-Smirnov distance to real)", "",
          "| statistic | real | synthetic (base) | KS | synthetic (calibrated) | KS |", "|---|---|---|---|---|---|"]
    f = lambda q: "—" if not q.get("n") else f"{q['p5']} / {q['p50']} / {q['p95']} (n={q['n']})"
    for k, c in rep["statistics"].items():
        L.append(f"| {k} | {f(c['real'])} | {f(c['synthetic_base'])} | {c['ks_real_vs_base']} | "
                 f"{f(c['synthetic_calibrated'])} | {c['ks_real_vs_calibrated']} |")
    if len(rep["real_by_media"]) > 1:
        L += ["", "## Real statistics by media", "", "| statistic | " + " | ".join(rep["real_by_media"]) + " |",
              "|---|" + "---|" * len(rep["real_by_media"])]
        for k in STAT_KEYS:
            L.append(f"| {k} | " + " | ".join(f(rep["real_by_media"][m][k]) for m in rep["real_by_media"]) + " |")
    L += ["", "Statistics are computed at a 2000 px image diagonal. Occlusion, frame jitter and the glare spot size are "
          "not measured and keep their base values.", ""]
    return "\n".join(L)
