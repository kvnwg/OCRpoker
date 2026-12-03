"""Dataset manifest: schema, I/O and validation.

A dataset directory contains::

    manifest.jsonl     one JSON object per sample (schema below)
    layouts/*.yaml     layout specs referenced by ``layout_id``
    images/...         media referenced relative to the dataset root
    splits.json        produced by ``visrec split`` (never hand-edited)

Sample schema (keys marked * are required)::

    sample_id*        unique string
    image             relative path to an image   } exactly one of
    video, frame_index relative path + frame idx  } image / video
    layout_id*        layout describing the fields
    session_id*       recording session (unit of hold-out)
    interface_family* interface family (unit of OOD hold-out)
    source*           "camera" | "synthetic" | "screenshot"
    screen_quad       [[x,y]*4] TL,TR,BR,BL of the active display area, if annotated
    labels*           {field_name: text | null}; null = field present but unreadable
                      (occluded/off-screen): correct output is a non-accepted status
    capture           free-form capture metadata (device, distance, degradation params)
    tags              list of strings

For ``source == "camera"`` the ``capture`` dict must carry the provenance keys in
``CAMERA_PROVENANCE_KEYS`` (non-empty; ``capture_date`` as YYYY-MM-DD); ``visrec validate``
reports a missing or empty key as an error. See DATASETS.md.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from ..io.images import SequentialVideoReader, load_image
from ..layout import LayoutRegistry

SOURCES = {"camera", "synthetic", "screenshot"}
REQUIRED = ("sample_id", "layout_id", "session_id", "interface_family", "source", "labels")
# Provenance every real camera sample must carry in ``capture`` (enforced by validate_dataset).
CAMERA_PROVENANCE_KEYS = (
    "device_model",      # capture device, e.g. "iPhone 15 Pro"
    "capture_session",   # physical capture session (session_id is the per-family hold-out unit)
    "capture_date",      # YYYY-MM-DD
    "distance_bucket",   # e.g. near | mid | far (measured or nominal; "unknown" allowed but explicit)
    "angle_bucket",      # e.g. frontal | oblique | steep
    "lighting",          # e.g. room_on | dark | glare
    "monitor_model",     # display that was photographed
    "content_owner",     # who owns what is shown on the screen
    "authorization",     # reference to the permission to capture and use it for research
)


def camera_provenance_errors(capture: dict[str, Any] | None) -> list[str]:
    """Problems with the provenance of one camera sample (empty list = complete)."""
    cap = capture or {}
    errs = [f"capture.{k} missing" for k in CAMERA_PROVENANCE_KEYS
            if cap.get(k) is None or (isinstance(cap.get(k), str) and not cap.get(k).strip())]
    d = cap.get("capture_date")
    if d is not None and "capture.capture_date missing" not in errs:
        import datetime as _dt
        try:
            _dt.date.fromisoformat(str(d))
        except ValueError:
            errs.append(f"capture.capture_date {d!r} is not YYYY-MM-DD")
    return errs


@dataclass
class Sample:
    sample_id: str
    layout_id: str
    session_id: str
    interface_family: str
    source: str
    labels: dict[str, str | None]
    image: str | None = None
    video: str | None = None
    frame_index: int | None = None
    screen_quad: list[list[float]] | None = None
    capture: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Sample":
        missing = [k for k in REQUIRED if k not in d]
        if missing:
            raise ValueError(f"sample {d.get('sample_id')}: missing keys {missing}")
        known = set(cls.__dataclass_fields__)
        extra = set(d) - known
        if extra:
            raise ValueError(f"sample {d.get('sample_id')}: unknown keys {sorted(extra)}")
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        return {k: v for k, v in d.items() if v is not None and v != [] and v != {} or k == "labels"}

    @property
    def quad(self) -> np.ndarray | None:
        return None if self.screen_quad is None else np.asarray(self.screen_quad, np.float32)


class Dataset:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.samples: list[Sample] = list(read_manifest(self.root / "manifest.jsonl"))
        self._by_id = {s.sample_id: s for s in self.samples}
        layout_dir = self.root / "layouts"
        self.layouts = LayoutRegistry(layout_dir) if layout_dir.exists() else None
        self._video = SequentialVideoReader()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, sample_id: str) -> Sample:
        return self._by_id[sample_id]

    def load(self, s: Sample) -> np.ndarray:
        if s.image is not None:
            return load_image(self.root / s.image)
        assert s.video is not None and s.frame_index is not None
        return self._video.read(self.root / s.video, s.frame_index)

    def split(self, name: str) -> list[Sample]:
        splits = json.loads((self.root / "splits.json").read_text())
        return [self._by_id[i] for i in splits["splits"][name]]

    def manifest_sha256(self) -> str:
        return file_sha256(self.root / "manifest.jsonl")


def read_manifest(path: str | Path) -> Iterator[Sample]:
    with open(path) as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield Sample.from_dict(json.loads(line))
            except Exception as e:
                raise ValueError(f"{path}:{ln}: {e}") from e


def write_manifest(samples: list[Sample], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for s in samples:
            fh.write(json.dumps(s.to_dict(), sort_keys=True) + "\n")


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "stats": self.stats}


def validate_dataset(root: str | Path, decode_images: bool = True) -> ValidationReport:
    """Structural + referential + content validation. Errors block use; warnings are reported."""
    root = Path(root)
    rep = ValidationReport()
    try:
        ds = Dataset(root)
    except Exception as e:  # schema errors are fatal
        rep.errors.append(str(e))
        return rep
    if ds.layouts is None:
        rep.errors.append("no layouts/ directory")
        return rep

    seen: set[str] = set()
    session_family: dict[str, str] = {}
    content_hash: dict[str, str] = {}
    n_labels = n_null = 0
    for s in ds.samples:
        sid = s.sample_id
        if sid in seen:
            rep.errors.append(f"{sid}: duplicate sample_id")
        seen.add(sid)
        if s.source not in SOURCES:
            rep.errors.append(f"{sid}: source {s.source!r} not in {sorted(SOURCES)}")
        if s.source == "camera":
            for e in camera_provenance_errors(s.capture):
                rep.errors.append(f"{sid}: camera provenance: {e}")
        if (s.image is None) == (s.video is None):
            rep.errors.append(f"{sid}: exactly one of image/video required")
        if s.video is not None and s.frame_index is None:
            rep.errors.append(f"{sid}: video sample without frame_index")
        media = s.image or s.video
        if media is not None and not (root / media).exists():
            rep.errors.append(f"{sid}: missing media {media}")
            continue
        fam = session_family.setdefault(s.session_id, s.interface_family)
        if fam != s.interface_family:
            rep.errors.append(f"{sid}: session {s.session_id} spans families {fam} and {s.interface_family}")
        if s.layout_id not in ds.layouts:
            rep.errors.append(f"{sid}: unknown layout {s.layout_id}")
            continue
        layout = ds.layouts[s.layout_id]
        names = {f.name for f in layout.fields}
        for k, v in s.labels.items():
            if k not in names:
                rep.errors.append(f"{sid}: label for unknown field {k}")
            elif v is None:
                n_null += 1
            else:
                n_labels += 1
                from ..validate.normalize import normalize
                spec = layout.field(k)
                if not spec.regex.match(normalize(v, spec.kind)):
                    rep.warnings.append(f"{sid}: label {k}={v!r} does not match field pattern")
        unl = names - set(s.labels)
        if unl:
            rep.warnings.append(f"{sid}: unlabelled fields {sorted(unl)} (excluded from scoring)")
        if s.image is not None:
            h = file_sha256(root / s.image)
            if h in content_hash:
                rep.errors.append(f"{sid}: identical image content to {content_hash[h]}")
            content_hash[h] = sid
            if decode_images:
                try:
                    img = load_image(root / s.image)
                except IOError as e:
                    rep.errors.append(f"{sid}: {e}")
                    continue
                if s.screen_quad is not None:
                    q = np.asarray(s.screen_quad)
                    H, W = img.shape[:2]
                    if q.shape != (4, 2):
                        rep.errors.append(f"{sid}: screen_quad must be 4x2")
                    elif (q[:, 0] < -0.5 * W).any() or (q[:, 0] > 1.5 * W).any() or \
                         (q[:, 1] < -0.5 * H).any() or (q[:, 1] > 1.5 * H).any():
                        rep.errors.append(f"{sid}: screen_quad far outside image")
    rep.stats = {
        "samples": len(ds.samples),
        "sessions": len(session_family),
        "families": len(set(session_family.values())),
        "labelled_fields": n_labels,
        "unreadable_fields": n_null,
        "sources": {src: sum(s.source == src for s in ds.samples) for src in SOURCES},
    }
    return rep
