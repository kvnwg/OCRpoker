"""Image and video ingestion. Everything is returned as BGR uint8 numpy arrays."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


def load_image(path: str | Path) -> np.ndarray:
    # imdecode handles non-ASCII paths, unlike imread on some platforms
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"could not decode image: {path}")
    return img


def save_image(path: str | Path, img: np.ndarray, jpeg_quality: int = 95) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if ext in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f"could not encode image: {path}")
    buf.tofile(str(path))


@dataclass
class VideoFrame:
    index: int
    timestamp_s: float
    image: np.ndarray


def iter_video_frames(path: str | Path, every_n: int = 1, start: int = 0,
                      max_frames: int | None = None) -> Iterator[VideoFrame]:
    """Yield decoded frames from a prerecorded video file."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    try:
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        idx, emitted = start, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if (idx - start) % every_n == 0:
                yield VideoFrame(idx, idx / fps if fps > 0 else float("nan"), frame)
                emitted += 1
                if max_frames is not None and emitted >= max_frames:
                    break
            idx += 1
    finally:
        cap.release()


def read_video_frame(path: str | Path, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise IOError(f"could not read frame {index} of {path}")
    return frame


class SequentialVideoReader:
    """Exact frame access by decode-order index, efficient for increasing indices.

    ``frame_index`` in a manifest is the index of the frame in decode order (as produced by
    ``iter_video_frames``). Container seeking (``CAP_PROP_POS_FRAMES``) is not frame-accurate for
    every codec, so this reader always decodes forward from the start of the file, and keeps the
    capture open between calls: evaluating frames of one video in increasing order costs a single
    decoding pass. A request for an earlier frame re-opens the file.
    """

    def __init__(self) -> None:
        self._path: str | None = None
        self._cap: cv2.VideoCapture | None = None
        self._next = 0
        self._last: tuple[int, np.ndarray] | None = None

    def read(self, path: str | Path, index: int) -> np.ndarray:
        path = str(path)
        if self._last is not None and self._path == path and self._last[0] == index:
            return self._last[1]
        if self._cap is None or self._path != path or index < self._next:
            self.close()
            self._cap = cv2.VideoCapture(path)
            if not self._cap.isOpened():
                self._cap = None
                raise IOError(f"could not open video: {path}")
            self._path, self._next = path, 0
        while self._next < index:
            if not self._cap.grab():
                raise IOError(f"could not read frame {index} of {path} (ends at {self._next})")
            self._next += 1
        ok, frame = self._cap.read()
        if not ok:
            raise IOError(f"could not read frame {index} of {path}")
        self._next += 1
        self._last = (index, frame)
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._cap, self._path, self._next, self._last = None, None, 0, None


def video_frame_times(path: str | Path) -> tuple[list[float], float]:
    """Presentation time (s) of every frame in decode order, and the container fps.

    Uses ``CAP_PROP_POS_MSEC`` (variable-frame-rate safe); falls back to index / fps when the
    backend reports no or non-monotonic timestamps.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    ts: list[float] = []
    try:
        while cap.grab():
            ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    finally:
        cap.release()
    if len(ts) > 1 and (not np.all(np.diff(ts) > 0)) and fps > 0:
        ts = [i / fps for i in range(len(ts))]
    return ts, float(fps)


def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian: a cheap focus / motion-blur score for frame selection."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
