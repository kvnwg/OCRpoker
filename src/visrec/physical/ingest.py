"""Session folder -> standard dataset (manifest.jsonl + layouts + media) with provenance.

Session folder (what the owner hands over)::

    session.yaml            descriptor (see deck.session_template_yaml)
    photos/                 JPEG/PNG photos (HEIC must be converted first; device_session.sh does it)
    videos/                 MOV/MP4 recordings, one per timed block
    screenshots/            optional clean digital baseline (PNG screenshots of the slideshow)
    screen_recordings/      optional clean digital baseline (screen recordings of the slideshow)
    playback_*.json         optional logs downloaded from the slideshow (key L)

Ground truth without manual labelling:

* slide identity: the slide code in the ring tags (photos, video frames); for video additionally the
  timestamp alignment to the timed schedule (alignment.py), so frames whose tags are unreadable
  (blur, glare) are kept rather than silently dropped;
* field values: from the deck manifest; a field whose ink box is < ``vis_threshold`` inside the
  frame is labelled ``null`` (correct behaviour: do not accept it);
* screen quad: the marker homography (``quad_source: markers``); for twins, the homography of the
  marker photo taken just before on a tripod, verified (``transferred``); for video frames without
  readable tags, interpolated between nearby marker frames, used for visibility only (the sample
  then has no ``screen_quad`` and is excluded from oracle-quad evaluation).

Rejected inputs are listed with reasons in ``ingest_report.json``; nothing is guessed.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from ..data.manifest import Sample, write_manifest
from ..geometry.screen import rectify
from ..io.images import IMAGE_EXTS, VIDEO_EXTS, load_image
from .alignment import AlignmentError, BlockSchedule, fit_alignment, select_frames
from .deck import load_deck, deck_sha256
from .holdout import Holdout, load_holdout
from .markers import (HI_OFFSET, LO_OFFSET, DIGIT_BASE, DetectedTag, MarkerFix, RingGeometry, TagDetector,
                      content_quad, locate_markers, polygon_visible_fraction, project, tag_role)

HEIC_EXTS = {".heic", ".heif"}
VIS_THRESHOLD = 0.98
MIN_TAG_PX = 14.0      # marker quads from smaller tags are too imprecise to serve as oracle ground truth
DIST_BUCKETS = ((0.70, "near"), (0.40, "mid"), (0.0, "far"))      # fraction of the frame spanned
ANGLE_BUCKETS = ((40.0, "steep"), (15.0, "oblique"), (0.0, "frontal"))  # view angle, degrees
FULL_FRAME_DIAG_MM = 43.2666


# ----------------------------------------------------------------------------- session
@dataclass
class SessionInfo:
    session: str
    capture_date: str
    device_model: str | None
    monitor_model: str | None
    lighting: str
    operator: str
    content_owner: str | None
    authorization: str | None
    license: str | None
    monitor_width_mm: float | None = None
    focal_35mm: float | None = None
    simulated: bool = False
    deck: str | None = None
    notes: str = ""
    path: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


def load_session(session_dir: str | Path) -> SessionInfo:
    p = Path(session_dir) / "session.yaml"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: copy the deck's session_template.yaml and fill it in")
    d = yaml.safe_load(p.read_text()) or {}
    for k in ("session", "capture_date"):
        if not d.get(k):
            raise ValueError(f"{p}: '{k}' is required")
    date = str(d["capture_date"])
    dt.date.fromisoformat(date)
    cam = d.get("camera") or {}
    deck = d.get("deck")
    if deck and not Path(deck).is_absolute():
        deck = str((p.parent / deck).resolve())
    return SessionInfo(str(d["session"]), date, d.get("device_model"), d.get("monitor_model"),
                       d.get("lighting") or "room_on", d.get("operator") or "owner", d.get("content_owner"),
                       d.get("authorization"), d.get("license"), d.get("monitor_width_mm"), cam.get("focal_35mm"),
                       bool(d.get("simulated", False)), deck, d.get("notes") or "", str(p.parent.resolve()), d)


def read_exif(path: str | Path) -> dict[str, Any]:
    try:
        from PIL import Image
        with Image.open(path) as im:
            ex = im.getexif()
            sub = ex.get_ifd(0x8769)
    except Exception:
        return {}
    out = {"make": ex.get(271), "model": ex.get(272), "datetime_original": sub.get(36867),
           "subsec": sub.get(37521), "focal_35mm": sub.get(41989), "lens": sub.get(42036),
           "exposure_time": sub.get(33434), "iso": sub.get(34855)}
    return {k: (float(v) if k in ("focal_35mm", "exposure_time") and v is not None else
                (v if isinstance(v, (int, float, str)) or v is None else str(v))) for k, v in out.items() if v is not None}


def _exif_time(e: dict[str, Any]) -> str | None:
    if not e.get("datetime_original"):
        return None
    frac = "".join(ch for ch in str(e.get("subsec", "0")) if ch.isdigit()) or "0"
    return f"{e['datetime_original']}.{frac[:6]:0<6}"   # "5" = 0.5 s, "12" = 0.12 s


# ----------------------------------------------------------------------------- geometry helpers
def _geom_for(deck: dict[str, Any], slide: dict[str, Any]) -> RingGeometry:
    if not slide.get("family"):
        return deck["_card_geom"]
    return deck["_twin_geom" if slide["kind"] == "twin" else "_geom"][slide["family"]]


def identify(tags: list[DetectedTag], size: tuple[int, int], deck: dict[str, Any],
             expected: int | None = None) -> tuple[MarkerFix, dict[str, Any] | None]:
    """Slide identity + homography. Tries every hi/lo combination present (stray or torn tags make
    several) and keeps the geometrically consistent one; ``expected`` (from the video schedule) adds
    a candidate so corner tags alone can give geometry when the digits are unreadable."""
    hi = {t.tag_id - HI_OFFSET for t in tags if tag_role(t.tag_id) == "hi"}
    lo = {t.tag_id - LO_OFFSET for t in tags if tag_role(t.tag_id) == "lo"}
    cands = [h * DIGIT_BASE + l for h in sorted(hi) for l in sorted(lo) if h * DIGIT_BASE + l in deck["_by_code"]]
    if expected is not None and expected not in cands:
        cands.append(expected)
    best: tuple[tuple, MarkerFix, dict[str, Any]] | None = None
    for code in cands:
        slide = deck["_by_code"][code]
        fix = locate_markers(tags, _geom_for(deck, slide), image_size=size)
        rank = (fix.code == code and fix.code_status == "ok", fix.geometry_status == "ok", fix.n_tags)
        if best is None or rank > best[0]:
            best = (rank, fix, slide)
    if best is None:
        status = "conflict" if (len(hi) > 1 or len(lo) > 1) else "missing"
        return MarkerFix(None, status, "insufficient", ids=sorted(t.tag_id for t in tags)), None
    return best[1], best[2]


def _focal_px(size: tuple[int, int], f35: float | None) -> float | None:
    if not f35:
        return None
    return float(f35) / FULL_FRAME_DIAG_MM * float(np.hypot(*size))


def measure_pose(H: np.ndarray, geom: RingGeometry, size: tuple[int, int], f35: float | None,
                 monitor_width_mm: float | None) -> dict[str, Any]:
    f = _focal_px(size, f35)
    if f is None:
        return {"method": "not_measured", "reason": "no focal length (EXIF or session.yaml camera.focal_35mm)"}
    obj2 = np.concatenate([geom.content_edges(), geom.ring_edges()])
    img = project(H, obj2)
    obj = np.c_[obj2, np.zeros(len(obj2))].astype(np.float64)
    K = np.array([[f, 0, (size[0] - 1) / 2], [0, f, (size[1] - 1) / 2], [0, 0, 1]], np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return {"method": "failed"}
    R, _ = cv2.Rodrigues(rvec)
    n = R[:, 2]
    view = float(np.degrees(np.arccos(min(1.0, abs(n[2])))))
    out = {"method": "pnp", "view_angle_deg": round(view, 2),
           "yaw_deg": round(float(np.degrees(np.arctan2(n[0], n[2] if n[2] != 0 else 1e-9))), 2),
           "pitch_deg": round(float(np.degrees(np.arctan2(-n[1], n[2] if n[2] != 0 else 1e-9))), 2),
           "roll_deg": round(float(np.degrees(np.arctan2(-R[0, 1], R[1, 1]))), 2),
           "focal_px": round(f, 1)}
    if monitor_width_mm:
        W = geom.display[0]
        c = R @ np.array([geom.display[0] / 2, geom.display[1] / 2, 0.0]) + tvec.ravel()
        out["distance_mm"] = round(float(np.linalg.norm(c)) * float(monitor_width_mm) / W, 1)
    return out


def tag_px(H: np.ndarray, geom: RingGeometry) -> float | None:
    """Mean side length (image px) of the corner tags under homography H."""
    sides = []
    for s in geom.slots:
        if s.role != "corner":
            continue
        q = project(H, s.corners())
        sides += [float(np.linalg.norm(q[(k + 1) % 4] - q[k])) for k in range(4)]
    return float(np.mean(sides)) if sides else None


def screen_fraction(quad: np.ndarray, size: tuple[int, int]) -> float:
    q = np.asarray(quad, float)
    w = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
    h = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    return float(max(w / size[0], h / size[1]))


def bucket(value: float, table: tuple[tuple[float, str], ...]) -> str:
    for lo, name in table:
        if value >= lo:
            return name
    return table[-1][1]


def _grad(gray: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.2)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def content_ncc(img: np.ndarray, quad: np.ndarray, render: np.ndarray, width: int = 480) -> float:
    """Registration check: NCC of gradient magnitudes, rectified photo vs rendered content."""
    h, w = render.shape[:2]
    size = (width, max(8, int(round(h * width / w))))
    rect = rectify(img, quad, *size)
    ref = cv2.resize(render, size, interpolation=cv2.INTER_AREA)
    a = _grad(cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)); b = _grad(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY))
    a -= a.mean(); b -= b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else 0.0


NCC_WIDTH = 480


def values_ncc(img: np.ndarray, quad: np.ndarray, render_small: np.ndarray, ink_boxes: dict[str, Any],
               content_size: tuple[int, int]) -> float:
    """NCC restricted to the (dilated) value ink boxes: slides of one family share everything else,
    so only this distinguishes them."""
    h, w = render_small.shape[:2]
    rect = rectify(img, quad, w, h)
    sx, sy = w / content_size[0], h / content_size[1]
    m = np.zeros((h, w), np.uint8)
    for b in ink_boxes.values():
        x0, y0, x1, y1 = b
        pad = 0.25 * (y1 - y0)
        cv2.rectangle(m, (int((x0 - pad) * sx), int((y0 - pad) * sy)), (int((x1 + pad) * sx), int((y1 + pad) * sy)), 1, -1)
    if m.sum() < 30:
        return 0.0
    a = _grad(cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY))[m > 0]; b = _grad(cv2.cvtColor(render_small, cv2.COLOR_BGR2GRAY))[m > 0]
    a -= a.mean(); b -= b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else 0.0


# ----------------------------------------------------------------------------- ingestor
@dataclass
class Frame:
    """Marker result for one photo or video frame."""
    index: int
    t: float | None
    size: tuple[int, int]
    fix: MarkerFix
    slide: dict[str, Any] | None
    tags: list[DetectedTag] | None = None
    seq: dict[str, Any] | None = None      # set when identified by sequence + content matching

    @property
    def code(self) -> int | None:
        return self.slide["code"] if (self.slide is not None and self.fix.code_status == "ok"
                                       and self.fix.code == self.slide["code"]) else None


class Ingestor:
    def __init__(self, session_dir: str | Path, out: str | Path, deck_dir: str | Path | None = None,
                 kind: str = "camera", holdout: Holdout | None = None, detector: TagDetector | None = None,
                 vis_threshold: float = VIS_THRESHOLD, detect_stride: int = 1, link: bool = True,
                 photos_dir: str | Path | None = None, videos_dir: str | Path | None = None):
        if kind not in ("camera", "screen"):
            raise ValueError("kind must be camera|screen")
        self.sess = load_session(session_dir)
        deck_dir = deck_dir or self.sess.deck
        if not deck_dir:
            raise ValueError("no deck: pass --deck or set 'deck:' in session.yaml")
        self.deck = load_deck(deck_dir)
        self.deck_dir = Path(deck_dir)
        self.holdout = holdout or load_holdout()
        if self.deck["seal_sha256"] != self.holdout.seal_sha256:
            raise ValueError(f"deck was built under seal {self.deck['seal_sha256'][:12]}, "
                             f"repository seal is {self.holdout.seal_sha256[:12]}")
        if self.sess.session != self.deck["session"]:
            raise ValueError(f"session.yaml says {self.sess.session} but the deck is for {self.deck['session']}")
        if dt.date.fromisoformat(self.sess.capture_date) < self.holdout.sealed_on:
            raise ValueError("capture_date precedes the sealed held-out assignment")
        self.kind, self.out = kind, Path(out)
        self.det = detector or TagDetector()
        self.vis_threshold, self.stride, self.link = vis_threshold, max(1, int(detect_stride)), link
        self._dir_override = (Path(photos_dir) if photos_dir else None, Path(videos_dir) if videos_dir else None)
        # photos converted from HEIC (device_session.sh, sips): their JPEG tables describe the conversion
        orig = Path(self.sess.path) / "photos"
        self._heic = ({q.stem for q in orig.rglob("*") if q.suffix.lower() in (".heic", ".heif")}
                      if kind == "camera" and photos_dir and orig.is_dir() else set())
        self.blocks = {b["name"]: b for b in self.deck["blocks"]}
        self.code_block = {c: b["name"] for b in self.deck["blocks"] for c in b["items"]}
        stamp = self.sess.capture_date.replace("-", "")
        self.uid = f"{'sim-' if self.sess.simulated else ''}{self.deck['deck_id']}-{stamp}" + ("-screen" if kind == "screen" else "")
        self.samples: list[Sample] = []
        self.rejects: list[dict[str, Any]] = []
        self.report: dict[str, Any] = {"photos": {}, "videos": {}, "warnings": []}
        self._clean_copied: set[int] = set()
        self._renders: dict[int, np.ndarray] = {}

    # -------------------------------------------------------------- media
    def _dirs(self) -> tuple[Path, Path]:
        root = Path(self.sess.path)
        ph, vd = ((root / "photos", root / "videos") if self.kind == "camera"
                  else (root / "screenshots", root / "screen_recordings"))
        return self._dir_override[0] or ph, self._dir_override[1] or vd

    @staticmethod
    def _list(d: Path, exts: set[str]) -> list[Path]:
        if not d.exists():
            return []
        return sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in exts
                      and not any(part.startswith((".", "_")) for part in p.relative_to(d).parts))

    def _place(self, src: Path, sub: str) -> str:
        rel = f"{sub}/{src.name}"
        dst = self.out / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                if not self.link:
                    raise OSError
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        return rel

    def _clean(self, slide: dict[str, Any]) -> str:
        code = slide["code"] if slide["kind"] != "twin" else slide["twin_of"]
        rel = f"clean/{code}.png"
        if code not in self._clean_copied:
            (self.out / "clean").mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.deck_dir / slide["content_image"], self.out / rel)
            self._clean_copied.add(code)
        return rel

    def _render(self, slide: dict[str, Any]) -> np.ndarray:
        """Content render at the NCC width (full-size renders of a whole session do not fit in 8 GB);
        a small LRU keeps the few renders that twin checks and the sequence fallback reuse."""
        code = slide["code"]
        if code in self._renders:
            self._renders[code] = self._renders.pop(code)
            return self._renders[code]
        full = load_image(self.deck_dir / slide["content_image"])
        h, w = full.shape[:2]
        small = cv2.resize(full, (NCC_WIDTH, max(8, int(round(h * NCC_WIDTH / w)))), interpolation=cv2.INTER_AREA)
        self._renders[code] = small
        while len(self._renders) > 64:
            self._renders.pop(next(iter(self._renders)))
        return small

    # -------------------------------------------------------------- sample construction
    def _block_nominal(self, slide: dict[str, Any]) -> dict[str, Any]:
        nom = dict(self.blocks[slide["block"]].get("nominal") or {})
        nom.setdefault("lighting", self.sess.lighting)
        return nom

    def _labels_and_geometry(self, slide: dict[str, Any], H: np.ndarray, size: tuple[int, int]
                             ) -> tuple[dict[str, str | None], dict[str, float], dict[str, float]]:
        geom = _geom_for(self.deck, slide)
        labels, vis, text_px = {}, {}, {}
        for name, value in slide["values"].items():
            box = slide["ink_boxes"][name]
            poly = project(H, geom.content_box_to_slide(tuple(box)))
            v = polygon_visible_fraction(poly, size)
            vis[name] = round(v, 4)
            labels[name] = value if v >= self.vis_threshold else None
            text_px[name] = round(float(0.5 * (np.linalg.norm(poly[3] - poly[0]) + np.linalg.norm(poly[2] - poly[1]))), 2)
        return labels, vis, text_px

    def _make_sample(self, sample_id: str, slide: dict[str, Any], media: dict[str, Any], H: np.ndarray | None,
                     size: tuple[int, int], gt: dict[str, Any], exif: dict[str, Any] | None = None,
                     img: np.ndarray | None = None) -> Sample:
        geom = _geom_for(self.deck, slide)
        fam = slide["family"]
        if media.get("kind") == "still" and Path(media["file"]).stem in self._heic:
            media = {**media, "converted_from": "heic"}
        labels, vis, text_px = self._labels_and_geometry(slide, H, size)
        quad = content_quad(H, geom)
        sfrac = screen_fraction(quad, size)
        nominal = self._block_nominal(slide)
        f35 = (exif or {}).get("focal_35mm") or self.sess.focal_35mm
        pose = measure_pose(H, geom, size, f35, self.sess.monitor_width_mm) if gt["quad_source"] != "none" else {}
        dist_b = bucket(sfrac, DIST_BUCKETS)
        if pose.get("method") == "pnp":
            ang_b, ang_src = bucket(pose["view_angle_deg"], ANGLE_BUCKETS), "measured"
        else:
            ang_b, ang_src = (nominal.get("angle") or "unknown"), "nominal"
        gt = dict(gt)
        gt.update({"H": np.round(H, 8).tolist(),
                   "ring_quad": np.round(project(H, geom.ring_edges()), 2).tolist() if geom.ring_px else None,
                   "content_edge_quad": np.round(project(H, geom.content_edges()), 2).tolist()})
        if img is not None and gt.get("content_ncc") is None:
            gt["content_ncc"] = round(content_ncc(img, quad, self._render(slide)), 4)
        tp = tag_px(H, _geom_for(self.deck, self.deck["_by_code"][slide["twin_of"]]) if slide["kind"] == "twin" else geom)
        gt["tag_px"] = None if tp is None else round(tp, 1)
        if gt["quad_source"] == "markers" and tp is not None and tp < MIN_TAG_PX:
            gt["quad_source"] = "markers_lowres"   # labels/visibility only, never an oracle quad
        is_camera = self.kind == "camera"
        capture: dict[str, Any] = {
            "capture_session": self.sess.session, "capture_uid": self.uid,
            "device_model": self.sess.device_model or ((exif or {}).get("model")) or ("screen capture" if not is_camera else None),
            "capture_date": self.sess.capture_date,
            "distance_bucket": dist_b if is_camera else "n/a", "distance_bucket_source": "measured" if is_camera else "n/a",
            "angle_bucket": ang_b if is_camera else "n/a", "angle_bucket_source": ang_src if is_camera else "n/a",
            "lighting": nominal.get("lighting") if is_camera else "n/a",
            "monitor_model": self.sess.monitor_model, "operator": self.sess.operator,
            "content_owner": self.sess.content_owner, "authorization": self.sess.authorization,
            "license": self.sess.license, "simulated": self.sess.simulated,
            "kit": {"kit_id": self.deck["kit_id"], "deck_id": self.deck["deck_id"], "seal_sha256": self.deck["seal_sha256"],
                    "deck_sha256": self._deck_sha},
            "slide": {"code": slide["code"], "slide_no": slide["slide_no"], "kind": slide["kind"],
                      "block": slide["block"], "twin_of": slide.get("twin_of"), "values": slide["values"]},
            "media": media, "nominal": nominal, "pose": pose, "screen_frac": round(sfrac, 4), "gt": gt,
            "visible_frac": vis, "text_px": text_px, "clean_image": self._clean(slide),
            "heldout": self.holdout.split_for(self.sess.session, fam),
        }
        if exif:
            capture["exif"] = exif
        tags = ["physical", media["kind"], slide["kind"], f"block_{slide['block']}", f"dist_{dist_b}",
                f"angle_{ang_b}", f"light_{nominal.get('lighting')}", f"support_{nominal.get('support', 'unknown')}"]
        if nominal.get("motion"):
            tags.append(f"motion_{nominal['motion']}")
        source = "synthetic" if self.sess.simulated else ("camera" if is_camera else "screenshot")
        keep_quad = gt["quad_source"] in ("markers", "transferred")
        s = Sample(sample_id=sample_id, layout_id=slide["layout_id"], session_id=f"{self.uid}__{fam}",
                   interface_family=fam, source=source, labels=labels,
                   screen_quad=np.round(quad, 2).tolist() if keep_quad else None,
                   capture=capture, tags=tags, **({"image": media["file"]} if media["kind"] == "still"
                                                  else {"video": media["file"], "frame_index": media["frame_index"]}))
        return s

    def _reject(self, what: str, reason: str, **kw: Any) -> None:
        self.rejects.append({"input": what, "reason": reason, **kw})

    # -------------------------------------------------------------- photos
    def ingest_photos(self, photo_dir: Path) -> None:
        files = self._list(photo_dir, IMAGE_EXTS | HEIC_EXTS)
        heic = [f for f in files if f.suffix.lower() in HEIC_EXTS]
        if heic:
            raise ValueError(f"{len(heic)} HEIC/HEIF files in {photo_dir}: convert them to JPEG first "
                             "(scripts/device_session.sh does this with macOS 'sips'), or set the iPhone to "
                             "Settings > Camera > Formats > Most Compatible")
        exifs = {f: read_exif(f) for f in files}
        fake = [f.name for f in files if exifs[f].get("make") == "visrec"]
        if fake and not self.sess.simulated:
            raise ValueError(f"{len(fake)} photos were generated by the visrec camera simulator (EXIF Make 'visrec'), "
                             f"e.g. {fake[0]}: they can never be ingested as camera data (session.yaml simulated: false)")
        if files and all(_exif_time(exifs[f]) for f in files):
            files.sort(key=lambda f: (_exif_time(exifs[f]), f.name))
            order = "exif_time"
        else:
            order = "filename"
        counts: dict[str, int] = {}
        # pass 1: identify every photo (images are not kept: an 8 GB machine cannot hold a session)
        frames: dict[Path, Frame] = {}
        for i, f in enumerate(files):
            try:
                img = load_image(f)
            except IOError as e:
                self._reject(f.name, f"unreadable: {e}"); counts["unreadable"] = counts.get("unreadable", 0) + 1
                continue
            size = (img.shape[1], img.shape[0])
            tags = self.det.detect(img)
            fix, slide = identify(tags, size, self.deck)
            frames[f] = Frame(i, None, size, fix, slide, tags if slide is None or fix.code is None else None)
        # pass 1b: photos whose slide code is unreadable but whose tags give geometry are identified
        # among the neighbouring slides of the deck order by content matching (never by guessing)
        self._sequence_fallback([f for f in files if f in frames], frames)
        # pass 2: samples, twin pairing with the immediately preceding marker photo (tripod)
        prev: tuple[Path, Frame, np.ndarray] | None = None
        for f in files:
            if f not in frames:
                prev = None
                continue
            img = load_image(f)
            st = self._photo(f, frames[f], img, exifs[f], prev)
            counts[st] = counts.get(st, 0) + 1
            prev = (f, frames[f], img) if st in ("marker", "marker_sequence") else None
        self.report["photos"] = {"dir": str(photo_dir), "files": len(files), "order": order, "status": counts}

    def _photo(self, f: Path, fr: Frame, img: np.ndarray, exif: dict[str, Any],
               prev: tuple[Path, Frame, np.ndarray] | None) -> str:
        slide, fix = fr.slide, fr.fix
        if fr.code is not None and slide["kind"] in ("title", "end"):
            return "card_ignored"
        if getattr(fr, "seq", None) is not None:
            gt = {"assignment": "sequence+content", "quad_source": "markers", "rms_px": fix.rms_px,
                  "n_tags": fix.n_tags, "hull_frac": round(fix.hull_frac, 4), **fr.seq}
            rel = self._place(f, "images")
            self.samples.append(self._make_sample(f"{self.uid}_{f.stem}", slide, {"kind": "still", "file": rel},
                                                  fix.H, fr.size, gt, exif, img))
            return "marker_sequence"
        if fr.code is not None and slide["kind"] == "marker":
            if not fix.has_geometry:
                self._reject(f.name, f"slide {fr.code} identified but marker geometry {fix.geometry_status}",
                             fix=fix.to_dict())
                return "no_geometry"
            gt = {"assignment": "marker_id", "quad_source": "markers", "rms_px": fix.rms_px, "n_tags": fix.n_tags,
                  "hull_frac": round(fix.hull_frac, 4)}
            rel = self._place(f, "images")
            self.samples.append(self._make_sample(f"{self.uid}_{f.stem}", slide, {"kind": "still", "file": rel},
                                                  fix.H, fr.size, gt, exif, img))
            return "marker"
        if fix.code_status == "conflict":
            self._reject(f.name, "conflicting slide codes in the tags", fix=fix.to_dict())
            return "conflict"
        # candidate twin: no code; pair with the immediately preceding marker photo (tripod)
        if prev is not None:
            pf, pfr, pimg = prev
            pcode = pfr.code if pfr.code is not None else pfr.slide["code"]
            twin = next((s for s in self.deck["slides"] if s.get("twin_of") == pcode and s["kind"] == "twin"), None)
            if twin is not None and pfr.size == fr.size:
                ok, why, info = self._verify_twin(img, pimg, pfr, twin)
                if ok:
                    gt = {"assignment": "sequence", "quad_source": "transferred", "rms_px": pfr.fix.rms_px,
                          "n_tags": 0, "paired_with": pf.name, **info}
                    rel = self._place(f, "images")
                    self.samples.append(self._make_sample(f"{self.uid}_{f.stem}", twin, {"kind": "still", "file": rel},
                                                          pfr.fix.H, fr.size, gt, exif, img))
                    return "twin"
                self._reject(f.name, f"twin of {pf.name} not verified: {why}", **info)
                return "twin_rejected"
        self._reject(f.name, "no slide code readable and not a verifiable twin", fix=fix.to_dict())
        return "unmatched"

    def _still_order(self) -> list[int]:
        return [c for b in self.deck["blocks"] if b["mode"] == "still" for c in b["items"]
                if self.deck["_by_code"][c]["kind"] == "marker"]

    def _sequence_fallback(self, files: list[Path], frames: dict[Path, Frame], max_cands: int = 4,
                           min_ncc: float = 0.3, min_margin: float = 0.1) -> None:
        order = self._still_order()
        pos = {c: i for i, c in enumerate(order)}
        known = [(k, frames[f].code) for k, f in enumerate(files)
                 if frames[f].code is not None and frames[f].code in pos]
        for k, f in enumerate(files):
            fr = frames[f]
            if fr.code is not None or fr.fix.code_status == "conflict" or not fr.tags:
                continue
            before = [c for j, c in known if j < k]
            after = [c for j, c in known if j > k]
            lo = pos[before[-1]] if before else (pos[after[0]] - 2 if after else None)
            hi = pos[after[0]] if after else (pos[before[-1]] + 2 if before else None)
            if lo is None:
                continue
            cands = order[max(0, lo): min(len(order), hi + 1)][:max_cands + 1]
            if not cands or len(cands) > max_cands:
                continue
            img = None
            scored = []
            for c in cands:
                fix, slide = identify(fr.tags, fr.size, self.deck, expected=c)
                if not fix.has_geometry or fix.code not in (None, c):
                    continue
                if img is None:
                    img = load_image(f)
                g = _geom_for(self.deck, slide)
                q = content_quad(fix.H, g)
                reg = content_ncc(img, q, self._render(slide))
                val = values_ncc(img, q, self._render(slide), slide["ink_boxes"], g.content_size)
                scored.append((val, reg, c, fix, slide))
            scored.sort(key=lambda x: -x[0])
            if not scored or scored[0][1] < min_ncc:
                continue
            margin = scored[0][0] - (scored[1][0] if len(scored) > 1 else 0.0)
            if margin < min_margin:
                continue
            val, reg, c, fix, slide = scored[0]
            fr.fix, fr.slide = fix, slide
            fr.seq = {"content_ncc": round(reg, 4), "values_ncc": round(val, 4), "values_ncc_margin": round(margin, 4),
                      "candidates": cands}

    def _verify_twin(self, img: np.ndarray, pimg: np.ndarray, pfr: Frame, twin: dict[str, Any]
                     ) -> tuple[bool, str, dict[str, Any]]:
        """The twin photo must show the full-bleed render exactly where the marker photo's homography
        puts it (tripod did not move), and must match it better than the inset marker layout does."""
        H = pfr.fix.H
        marker = self.deck["_by_code"][twin["twin_of"]]
        q_full = content_quad(H, _geom_for(self.deck, twin))
        q_inset = content_quad(H, _geom_for(self.deck, marker))
        ncc_twin = content_ncc(img, q_full, self._render(twin))
        ncc_inset = content_ncc(img, q_inset, self._render(marker))
        ncc_marker = content_ncc(pimg, q_inset, self._render(marker))
        info = {"content_ncc": round(ncc_twin, 4), "content_ncc_as_marker_layout": round(ncc_inset, 4),
                "content_ncc_marker_photo": round(ncc_marker, 4)}
        if ncc_twin < max(0.15, 0.85 * ncc_marker):
            return False, "content not registered with the marker photo's homography (camera moved?)", info
        if ncc_twin < ncc_inset + 0.05:
            return False, "photo does not look like the full-bleed twin slide", info
        return True, "", info

    # -------------------------------------------------------------- videos
    def ingest_videos(self, video_dir: Path) -> None:
        for f in self._list(video_dir, VIDEO_EXTS):
            try:
                self.report["videos"][f.name] = self._video(f)
            except Exception as e:  # a broken file must not stop the rest of the session
                self._reject(f.name, f"video failed: {type(e).__name__}: {e}")
                self.report["videos"][f.name] = {"error": f"{type(e).__name__}: {e}"}

    def _scan_video(self, f: Path) -> tuple[list[float], list[Frame], float]:
        cap = cv2.VideoCapture(str(f))
        if not cap.isOpened():
            raise IOError(f"could not open {f}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        times: list[float] = []
        frames: list[Frame] = []
        i = 0
        try:
            while True:
                ok = cap.grab()
                if not ok:
                    break
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                times.append(t)
                if i % self.stride == 0:
                    ok, img = cap.retrieve()
                    if ok:
                        size = (img.shape[1], img.shape[0])
                        tags = self.det.detect(img)
                        fix, slide = identify(tags, size, self.deck)
                        fr = Frame(i, t, size, fix, slide)
                        if fr.code is None and tags:
                            fr.tags = tags   # kept for a retry with the scheduled slide's geometry
                        frames.append(fr)
                i += 1
        finally:
            cap.release()
        if len(times) > 1 and not np.all(np.diff(times) > 0) and fps > 0:
            times = [k / fps for k in range(len(times))]
            for fr in frames:
                fr.t = times[fr.index]
        return times, frames, float(fps)

    def _video(self, f: Path) -> dict[str, Any]:
        times, frames, fps = self._scan_video(f)
        rel = self._place(f, "videos")
        rep: dict[str, Any] = {"frames": len(times), "fps": round(fps, 3), "scanned": len(frames),
                               "decoded": sum(fr.code is not None for fr in frames), "blocks": {}}
        by_index = {fr.index: fr for fr in frames}
        content = [fr for fr in frames if fr.code is not None and fr.slide["kind"] in ("marker",)]
        # compact per-frame geometry (decoded frames only) so any frame can be scored later (replay)
        geo = [fr for fr in content if fr.fix.has_geometry]
        (self.out / "frame_index").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.out / "frame_index" / f"{f.stem}.npz",
                            index=np.array([fr.index for fr in geo], np.int64),
                            t=np.array([fr.t for fr in geo], np.float64),
                            code=np.array([fr.code for fr in geo], np.int64),
                            H=np.array([fr.fix.H.ravel() for fr in geo], np.float64).reshape(-1, 9),
                            width=np.int64(geo[0].size[0] if geo else 0), height=np.int64(geo[0].size[1] if geo else 0),
                            times=np.asarray(times, np.float64))   # ingest's time base for every frame (replay)
        rep["frame_index"] = f"frame_index/{f.stem}.npz"
        rep["file"] = rel
        blocks_seen = sorted({self.code_block[fr.code] for fr in content if fr.code in self.code_block})
        logs = self._playback_logs()
        guard = float(self.deck["timing"]["guard_s"])
        k = int(self.deck["timing"]["frames_per_display"])
        phases = [0.5] if k == 1 else list(np.linspace(0.3, 0.7, k))
        for bname in blocks_seen:
            b = self.blocks[bname]
            obs = [fr for fr in content if self.code_block.get(fr.code) == bname]
            if b["mode"] == "timed":
                sched = BlockSchedule(bname, b["items"], b["steps"], float(b["interval_s"]), logs.get(bname))
                try:
                    al = fit_alignment([fr.t for fr in obs], [fr.code for fr in obs], sched, guard)
                except AlignmentError as e:
                    rep["blocks"][bname] = {"error": str(e)}
                    self._reject(f"{f.name}:{bname}", f"alignment failed: {e}")
                    continue
                brep = {"alignment": al.to_dict(), "selected": 0, "status": {},
                        "schedule": {"items": b["items"], "steps": b["steps"], "interval_s": b["interval_s"],
                                     "page_times": logs.get(bname)}}
                if al.agreement is None or al.agreement < 0.95:
                    brep["error"] = f"alignment agreement {al.agreement} < 0.95: block not used"
                    self._reject(f"{f.name}:{bname}", brep["error"])
                    rep["blocks"][bname] = brep
                    continue
                geo: dict[int, list[Frame]] = {}
                bad_steps: set[int] = set()
                for fr in frames:
                    if fr.code is None:
                        continue
                    j, ph = al.locate(fr.t)
                    if j is None:
                        continue
                    if fr.code == sched.code_at(j):
                        if fr.fix.has_geometry:
                            geo.setdefault(j, []).append(fr)
                    elif guard / max(sched.length(j) * al.r, 1e-6) <= ph <= 1 - guard / max(sched.length(j) * al.r, 1e-6):
                        bad_steps.add(j)   # a decoded frame contradicts the schedule inside this step
                brep["conflicted_steps"] = len(bad_steps)
                sel = select_frames(al, times, guard, phases)
                for step, idxs in sorted(sel.items()):
                    expected = sched.code_at(step)
                    for i in idxs:
                        if step in bad_steps:
                            self._reject(f"{f.name}#{i}", "step contradicted by a decoded frame (skipped/late slide?)")
                            st = "step_conflict"
                        else:
                            st = self._video_frame(f, rel, i, times[i], step, expected, by_index, geo.get(step, []), al, fps)
                        brep["status"][st] = brep["status"].get(st, 0) + 1
                brep["selected"] = sum(brep["status"].get(s, 0) for s in ("marker", "timestamp_markers", "interpolated"))
                rep["blocks"][bname] = brep
            else:
                rep["blocks"][bname] = self._video_still_block(f, rel, obs, k)
        return rep

    def _playback_logs(self) -> dict[str, list[float]]:
        """Step start times per block from downloaded playback logs (optional, newest run per block)."""
        out: dict[str, list[float]] = {}
        for p in sorted(Path(self.sess.path).glob("playback_*.json")):
            try:
                d = json.loads(p.read_text())
            except Exception:
                continue
            if d.get("deck_id") != self.deck["deck_id"]:
                continue
            cur, t0 = None, None
            for e in d.get("events", []):
                if e.get("type") == "block_start" and not e.get("autoplay"):
                    cur, t0 = e["block"], float(e["t0"])
                    out[cur] = []
                elif e.get("type") == "shown" and cur is not None and e.get("block") == cur and "step" in e:
                    steps = out[cur]
                    while len(steps) <= int(e["step"]):
                        steps.append(np.nan)
                    steps[int(e["step"])] = (float(e["t"]) - t0) / 1000.0
        clean = {}
        for b, L in out.items():
            if b not in self.blocks or len(L) < self.blocks[b]["steps"] or np.isnan(L[0]):
                continue
            L = list(L[: self.blocks[b]["steps"]])
            for j in range(len(L) - 2, -1, -1):     # a step never shown -> zero length (never located)
                if np.isnan(L[j]):
                    L[j] = L[j + 1]
            if not np.isnan(L[-1]) and all(np.diff(L) >= 0):
                clean[b] = L
        return clean

    def _video_frame(self, f: Path, rel: str, i: int, t: float, step: int, expected: int,
                     by_index: dict[int, Frame], step_geo: list[Frame], al: Any, fps: float) -> str:
        slide = self.deck["_by_code"][expected]
        fr = by_index.get(i)
        media = {"kind": "video", "file": rel, "frame_index": i, "t_s": round(t, 4), "step": step,
                 "phase": round(al.locate(t)[1], 4), "fps": round(fps, 3)}
        sid = f"{self.uid}_{f.stem}_f{i:06d}"
        if fr is not None and fr.code is not None:
            if fr.code != expected:
                self._reject(f"{f.name}#{i}", f"decoded slide {fr.code} but schedule says {expected}")
                return "conflict"
            if fr.fix.has_geometry:
                gt = {"assignment": "marker_id+timestamp", "quad_source": "markers", "rms_px": fr.fix.rms_px,
                      "n_tags": fr.fix.n_tags, "hull_frac": round(fr.fix.hull_frac, 4)}
                self.samples.append(self._make_sample(sid, slide, media, fr.fix.H, fr.size, gt))
                return "marker"
        if fr is not None and fr.fix.code_status == "conflict":
            self._reject(f"{f.name}#{i}", "conflicting codes (torn frame?) inside the guard band")
            return "conflict"
        if fr is not None and fr.tags:
            fix, _ = identify(fr.tags, fr.size, self.deck, expected=expected)
            if fix.has_geometry and fix.code in (None, expected):
                gt = {"assignment": "timestamp", "quad_source": "markers", "rms_px": fix.rms_px,
                      "n_tags": fix.n_tags, "hull_frac": round(fix.hull_frac, 4)}
                self.samples.append(self._make_sample(sid, slide, media, fix.H, fr.size, gt))
                return "timestamp_markers"
        # no usable tags in this frame: borrow geometry from marker frames of the same step (<= 0.5 s)
        near = [g for g in step_geo if abs(g.t - t) <= 0.5]
        before = max((g for g in near if g.t <= t), key=lambda g: g.t, default=None)
        after = min((g for g in near if g.t > t), key=lambda g: g.t, default=None)
        if before is None and after is None:
            self._reject(f"{f.name}#{i}", "no readable markers within 0.5 s of this frame (no geometry for labels)")
            return "no_geometry"
        if before is not None and after is not None and after.t > before.t:
            w = (t - before.t) / (after.t - before.t)
            H = (1 - w) * before.fix.H / before.fix.H[2, 2] + w * after.fix.H / after.fix.H[2, 2]
            src = "interpolated"
        else:
            g = before or after
            H, src = g.fix.H, "nearest"
        size = (before or after).size
        gt = {"assignment": "timestamp", "quad_source": src, "rms_px": None, "n_tags": 0,
              "geometry_from_frames": [g.index for g in (before, after) if g is not None]}
        self.samples.append(self._make_sample(sid, slide, media, H, size, gt))
        return "interpolated"

    def _video_still_block(self, f: Path, rel: str, obs: list[Frame], k: int) -> dict[str, Any]:
        """Still block recorded on video (e.g. autoplay screen recording): decoded, stable frames only."""
        runs: list[list[Frame]] = []
        for fr in sorted(obs, key=lambda x: x.index):
            if runs and runs[-1][-1].code == fr.code and fr.index - runs[-1][-1].index <= self.stride:
                runs[-1].append(fr)
            else:
                runs.append([fr])
        n = 0
        for run in runs:
            core = run[1:-1]  # guard: drop the first and last frame of every run
            if not core:
                continue
            picks = sorted({core[int(round(p * (len(core) - 1)))].index for p in ([0.5] if k == 1 else np.linspace(0.2, 0.8, k))})
            for fr in core:
                if fr.index not in picks or not fr.fix.has_geometry:
                    continue
                gt = {"assignment": "marker_id", "quad_source": "markers", "rms_px": fr.fix.rms_px,
                      "n_tags": fr.fix.n_tags, "hull_frac": round(fr.fix.hull_frac, 4)}
                media = {"kind": "video", "file": rel, "frame_index": fr.index, "t_s": round(fr.t, 4)}
                self.samples.append(self._make_sample(f"{self.uid}_{f.stem}_f{fr.index:06d}", fr.slide, media,
                                                      fr.fix.H, fr.size, gt))
                n += 1
        return {"mode": "still", "runs": len(runs), "selected": n}

    # -------------------------------------------------------------- main
    def run(self) -> dict[str, Any]:
        if (self.out / "manifest.jsonl").exists():
            raise FileExistsError(f"{self.out} already contains a dataset")
        self.out.mkdir(parents=True, exist_ok=True)
        self._deck_sha = deck_sha256(self.deck_dir)
        shutil.copytree(self.deck_dir / "layouts", self.out / "layouts", dirs_exist_ok=True)
        photo_dir, video_dir = self._dirs()
        self.ingest_photos(photo_dir)
        self.ingest_videos(video_dir)
        self.samples.sort(key=lambda s: s.sample_id)
        ids = [s.sample_id for s in self.samples]
        if len(ids) != len(set(ids)):
            raise RuntimeError("duplicate sample ids (same file name twice?)")
        write_manifest(self.samples, self.out / "manifest.jsonl")
        self._finish_report()
        (self.out / "ingest_report.json").write_text(json.dumps(self.report, indent=1, default=str))
        return self.report

    def _finish_report(self) -> None:
        s = self.samples
        rms = [x.capture["gt"]["rms_px"] for x in s if x.capture["gt"].get("rms_px") is not None]
        ncc = [x.capture["gt"]["content_ncc"] for x in s if x.capture["gt"].get("content_ncc") is not None]
        warnings = self.report["warnings"]
        exif_models = sorted({x.capture.get("exif", {}).get("model") for x in s if x.capture.get("exif", {}).get("model")})
        if self.sess.device_model and exif_models and self.sess.device_model not in exif_models:
            warnings.append(f"session.yaml device_model {self.sess.device_model!r} != EXIF {exif_models}")
        exif_dates = sorted({str(x.capture.get("exif", {}).get("datetime_original", ""))[:10].replace(":", "-")
                             for x in s if x.capture.get("exif", {}).get("datetime_original")})
        if exif_dates and any(d != self.sess.capture_date for d in exif_dates):
            warnings.append(f"EXIF capture dates {exif_dates} differ from session.yaml {self.sess.capture_date}")
        heldout = {}
        for x in s:
            k = x.capture["heldout"] or "dev"
            heldout[k] = heldout.get(k, 0) + 1
        self.report.update({
            "uid": self.uid, "kind": self.kind, "session": self.sess.session, "simulated": self.sess.simulated,
            "deck": {"deck_id": self.deck["deck_id"], "dir": str(self.deck_dir), "sha256": self._deck_sha,
                     "families_fingerprint": self.deck["families_fingerprint"], "reduced": self.deck.get("reduced")},
            "seal_sha256": self.holdout.seal_sha256,
            "samples": len(s), "by_kind": _count(x.capture["slide"]["kind"] for x in s),
            "by_assignment": _count(x.capture["gt"]["assignment"] for x in s),
            "by_quad_source": _count(x.capture["gt"]["quad_source"] for x in s),
            "by_split_role": heldout,
            "labels_null": sum(v is None for x in s for v in x.labels.values()),
            "labels_total": sum(len(x.labels) for x in s),
            "gt_rms_px": _dist(rms), "gt_content_ncc": _dist(ncc),
            "rejects": len(self.rejects), "reject_reasons": _count(r["reason"].split(":")[0] for r in self.rejects),
            "rejected": self.rejects[:500],
        })


def _count(xs: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in xs:
        out[str(x)] = out.get(str(x), 0) + 1
    return dict(sorted(out.items()))


def _dist(xs: list[float]) -> dict[str, Any]:
    if not xs:
        return {"n": 0}
    a = np.asarray(xs, float)
    return {"n": int(a.size), "median": round(float(np.median(a)), 4), "p95": round(float(np.percentile(a, 95)), 4),
            "min": round(float(a.min()), 4), "max": round(float(a.max()), 4)}


def ingest_session(session_dir: str | Path, out: str | Path, deck_dir: str | Path | None = None,
                   kind: str = "camera", **kw: Any) -> dict[str, Any]:
    return Ingestor(session_dir, out, deck_dir, kind, **kw).run()


def merge_datasets(sources: list[str | Path], out: str | Path) -> dict[str, Any]:
    """Combine ingested session datasets (e.g. for the owner's acceptance run, where test_ood spans
    sessions). Media are referenced through one symlink per source; layouts must agree."""
    from ..data.manifest import read_manifest
    from ..layout import load_layout
    out = Path(out)
    if (out / "manifest.jsonl").exists():
        raise FileExistsError(f"{out} already contains a dataset")
    (out / "layouts").mkdir(parents=True, exist_ok=True)
    samples: list[Sample] = []
    seen_layouts: dict[str, Any] = {}
    reports = []
    for src in sources:
        src = Path(src).resolve()
        rep = json.loads((src / "ingest_report.json").read_text())
        link = out / rep["uid"]
        if link.exists() or link.is_symlink():
            raise ValueError(f"duplicate source {rep['uid']}")
        link.symlink_to(src, target_is_directory=True)
        for lp in sorted((src / "layouts").glob("*.yaml")):
            lay = load_layout(lp)
            if lay.layout_id in seen_layouts and seen_layouts[lay.layout_id] != lay:
                raise ValueError(f"layout {lay.layout_id} differs between sources (decks built for other displays?)")
            if lay.layout_id not in seen_layouts:
                seen_layouts[lay.layout_id] = lay
                shutil.copy2(lp, out / "layouts" / lp.name)
        for s in read_manifest(src / "manifest.jsonl"):
            d = s.to_dict()
            for k in ("image", "video"):
                if d.get(k):
                    d[k] = f"{rep['uid']}/{d[k]}"
            if d.get("capture", {}).get("clean_image"):
                d["capture"]["clean_image"] = f"{rep['uid']}/{d['capture']['clean_image']}"
            samples.append(Sample.from_dict(d))
        reports.append({k: rep.get(k) for k in ("uid", "session", "kind", "simulated", "seal_sha256", "samples")})
    seals = {r["seal_sha256"] for r in reports}
    if len(seals) != 1:
        raise ValueError(f"sources were ingested under different seals: {seals}")
    samples.sort(key=lambda s: s.sample_id)
    write_manifest(samples, out / "manifest.jsonl")
    merged = {"uid": "merged-" + "+".join(r["uid"] for r in reports), "kind": "merged",
              "session": "+".join(r["session"] for r in reports), "simulated": any(r["simulated"] for r in reports),
              "seal_sha256": seals.pop(), "merged_from": reports, "samples": len(samples), "videos": {},
              "photos": {}, "warnings": [], "by_kind": _count(s.capture["slide"]["kind"] for s in samples),
              "by_assignment": _count(s.capture["gt"]["assignment"] for s in samples),
              "by_quad_source": _count(s.capture["gt"]["quad_source"] for s in samples),
              "by_split_role": _count(s.capture.get("heldout") or "dev" for s in samples),
              "labels_null": sum(v is None for s in samples for v in s.labels.values()),
              "labels_total": sum(len(s.labels) for s in samples), "gt_rms_px": {}, "gt_content_ncc": {},
              "rejects": 0, "reject_reasons": {}}
    (out / "ingest_report.json").write_text(json.dumps(merged, indent=1))
    return merged
