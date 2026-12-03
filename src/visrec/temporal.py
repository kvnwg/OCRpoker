"""Multi-frame consensus for prerecorded video.

Given per-frame results for a window over which the displayed content is
assumed constant (the caller segments windows, e.g. by frame differencing),
fuse them by voting over *accepted* values only. Disagreement yields
LOW_CONFIDENCE with a note; it never picks a winner by fiat.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np

from .types import FieldResult, FieldStatus, RecordResult


def fuse_records(records: list[RecordResult], min_votes: int = 2, min_agreement: float = 0.6) -> RecordResult:
    if not records:
        raise ValueError("no records to fuse")
    names = list(records[0].fields)
    fused: dict[str, FieldResult] = {}
    for name in names:
        accepted = [r.fields[name] for r in records if r.fields[name].status == FieldStatus.ACCEPTED]
        votes = Counter(f.value for f in accepted)
        n_frames = len(records)
        if not votes:
            fused[name] = FieldResult(name, FieldStatus.LOW_CONFIDENCE, None, None, None, None,
                                      notes=[f"no accepted reads in {n_frames} frames"])
            continue
        value, count = votes.most_common(1)[0]
        agreement = count / len(accepted)
        support = [f for f in accepted if f.value == value]
        conf = float(np.mean([f.confidence for f in support if f.confidence is not None] or [0.0]))
        note = f"{count}/{len(accepted)} accepted reads agree ({n_frames} frames)"
        if count >= min_votes and agreement >= min_agreement:
            fused[name] = FieldResult(name, FieldStatus.ACCEPTED, value, value, conf, conf, notes=[note])
        else:
            fused[name] = FieldResult(name, FieldStatus.LOW_CONFIDENCE, None, value, conf, conf,
                                      notes=["insufficient consensus: " + note])
    first = records[0]
    return RecordResult(f"{first.source_id}..{records[-1].source_id}", first.layout_id, fused, first.screen,
                        {"frames": float(len(records))})


def segment_static_windows(frames: list[np.ndarray], diff_threshold: float = 6.0) -> list[list[int]]:
    """Split a frame sequence where the mean abs difference (of small grey thumbnails) jumps."""
    if not frames:
        return []
    def thumb(f: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
        return cv2.resize(g, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    windows, cur = [], [0]
    prev = thumb(frames[0])
    for i in range(1, len(frames)):
        t = thumb(frames[i])
        if float(np.abs(t - prev).mean()) > diff_threshold:
            windows.append(cur); cur = []
        cur.append(i); prev = t
    windows.append(cur)
    return windows


def group_by_window(records: list[RecordResult], windows: list[list[int]]) -> dict[int, list[RecordResult]]:
    out: dict[int, list[RecordResult]] = defaultdict(list)
    for wi, idxs in enumerate(windows):
        out[wi] = [records[i] for i in idxs]
    return out
