"""Failure collection and categorisation.

Every scored field gets exactly one outcome category:

  correct                  accepted and exact
  correct_rejected         raw read was right but the gate rejected it (lost coverage)
  wrong_rejected           raw read was wrong and the gate rejected it (gate worked)
  missing                  no text produced / screen not found
  confident_incorrect/*    accepted but wrong; subtyped by error shape:
        digit_substitution  same length, only digits differ
        separator           differs only in , . : characters
        truncation          prediction is a strict substring of the truth
        insertion           truth is a strict substring of the prediction
        sign_or_symbol      differs only in - $ € £ %
        other
  hallucination            accepted a value for a field labelled unreadable
  correct_abstention       did not accept a field labelled unreadable

Crops of failures are written (from the oracle screen quad) for inspection.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ..data.manifest import Dataset, Sample
from ..geometry.screen import rectify
from ..io.images import save_image
from ..pipeline import PipelineConfig


def _strip(s: str, chars: str) -> str:
    return "".join(c for c in s if c not in chars)


def error_shape(pred: str, gt: str) -> str:
    if len(pred) == len(gt) and all((a == b) or (a.isdigit() and b.isdigit()) for a, b in zip(pred, gt)):
        return "digit_substitution"
    if _strip(pred, ",.:") == _strip(gt, ",.:"):
        return "separator"
    if _strip(pred, "-$€£%") == _strip(gt, "-$€£%"):
        return "sign_or_symbol"
    if pred and pred in gt:
        return "truncation"
    if gt in pred:
        return "insertion"
    return "other"


def categorize(row: dict[str, Any]) -> str:
    if not row["readable"]:
        return "hallucination" if row["accepted"] else "correct_abstention"
    if row["correct"]:
        return "correct"
    if row["status"] in ("not_detected", "no_screen"):
        return "missing"
    if row["accepted"]:
        return "confident_incorrect/" + error_shape(row["pred"] or "", row["gt"] or "")
    return "correct_rejected" if row["raw_correct"] else "wrong_rejected"


def analyze_failures(rows: list[dict[str, Any]], ds: Dataset | None = None, samples: list[Sample] | None = None,
                     crop_dir: str | Path | None = None, cfg: PipelineConfig | None = None,
                     max_crops_per_category: int = 40) -> dict[str, Any]:
    for r in rows:
        r["category"] = categorize(r)
    counts = Counter(r["category"] for r in rows)
    by_tag: dict[str, Counter] = defaultdict(Counter)
    by_kind: dict[str, Counter] = defaultdict(Counter)
    by_px: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        for t in r["tags"] or ["(none)"]:
            by_tag[t][r["category"]] += 1
        by_kind[r["kind"]][r["category"]] += 1
        px = r.get("text_px")
        bucket = "unknown" if px is None else ("<8" if px < 8 else "8-12" if px < 12 else "12-16" if px < 16
                                               else "16-24" if px < 24 else ">=24")
        by_px[bucket][r["category"]] += 1

    def err_rate(c: Counter) -> float:
        n = sum(c.values())
        return round(1 - (c["correct"] + c["correct_abstention"]) / n, 4) if n else 0.0

    out: dict[str, Any] = {
        "counts": dict(counts.most_common()),
        "error_rate_by_tag": {t: {"n": sum(c.values()), "error_rate": err_rate(c)} for t, c in sorted(by_tag.items())},
        "error_rate_by_kind": {k: {"n": sum(c.values()), "error_rate": err_rate(c)} for k, c in sorted(by_kind.items())},
        "error_rate_by_text_px": {k: {"n": sum(c.values()), "error_rate": err_rate(c)} for k, c in sorted(by_px.items())},
        "confident_incorrect_examples": [
            {k: r[k] for k in ("sample_id", "field", "gt", "pred", "conf", "text_px", "tags")}
            for r in rows if r["category"].startswith("confident_incorrect") or r["category"] == "hallucination"
        ][:200],
    }
    if crop_dir is not None and ds is not None and samples is not None:
        _dump_crops(rows, ds, samples, Path(crop_dir), max_crops_per_category)
    return out


def _dump_crops(rows: list[dict[str, Any]], ds: Dataset, samples: list[Sample], out: Path, cap: int) -> None:
    by_id = {s.sample_id: s for s in samples}
    per_cat: Counter = Counter()
    cache: dict[str, np.ndarray] = {}
    for r in rows:
        cat = r["category"]
        if cat in ("correct", "correct_abstention") or per_cat[cat] >= cap:
            continue
        s = by_id[r["sample_id"]]
        if s.quad is None:
            continue
        lay = ds.layouts[s.layout_id]
        if s.sample_id not in cache:
            cache = {s.sample_id: rectify(ds.load(s), s.quad, lay.canvas_width, lay.canvas_height)}
        x0, y0, x1, y1 = lay.field(r["field"]).pixel_box(lay.canvas_width, lay.canvas_height, 0.1)
        crop = cache[s.sample_id][y0:y1, x0:x1]
        if crop.size == 0:
            continue
        safe = lambda v: "".join(ch if ch.isalnum() or ch in ".-" else "_" for ch in str(v))[:24]
        save_image(out / cat.replace("/", "__") / f"{s.sample_id}__{r['field']}__gt-{safe(r['gt'])}__pred-{safe(r['pred'] or r['raw'])}.png", crop)
        per_cat[cat] += 1
