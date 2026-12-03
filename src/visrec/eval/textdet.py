"""Text-detection evaluation on rectified screens.

Ground truth = ink boxes of *readable* labelled fields. Only recall is a
meaningful metric here: screens also contain unlabelled text (captions,
headers), so unmatched detections are not necessarily false positives.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..data.manifest import Dataset
from ..engines import OCREngine
from ..geometry.screen import rectify
from .metrics import percentiles


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def eval_text_detection(ds: Dataset, split: str, engine: OCREngine, iou_thr: float = 0.5,
                        limit: int | None = None) -> dict[str, Any]:
    samples = [s for s in ds.split(split) if s.quad is not None and "ink_boxes_norm" in (s.capture or {})]
    if limit:
        samples = samples[:limit]
    hits = total = n_det = 0
    lat = []
    small_hits = small_total = 0
    for s in samples:
        lay = ds.layouts[s.layout_id]
        W, H = lay.canvas_width, lay.canvas_height
        img = rectify(ds.load(s), s.quad, W, H)
        t0 = time.perf_counter()
        quads = engine.detect_text(img)
        lat.append((time.perf_counter() - t0) * 1000)
        n_det += len(quads)
        det = [(float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())) for q in quads]
        for name, b in s.capture["ink_boxes_norm"].items():
            if s.labels.get(name) is None:
                continue
            gt = (b[0] * W, b[1] * H, b[2] * W, b[3] * H)
            hit = any(_iou(gt, d) >= iou_thr for d in det)
            hits += hit; total += 1
            if (s.capture.get("text_px") or {}).get(name, 99) < 12:
                small_hits += hit; small_total += 1
    return {"engine": engine.version(), "split": split, "images": len(samples), "iou_threshold": iou_thr,
            "field_recall": round(hits / total, 4) if total else None, "fields": total,
            "small_text_recall(<12px)": round(small_hits / small_total, 4) if small_total else None,
            "small_text_fields": small_total, "detections_per_image": round(n_det / max(len(samples), 1), 2),
            "latency_ms": percentiles(lat)}
