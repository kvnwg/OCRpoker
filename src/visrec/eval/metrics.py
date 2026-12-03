"""Benchmark metrics.

Definitions (all field-level metrics are over *labelled* fields):

readable field     label is a string; the correct behaviour is to ACCEPT the exact value
unreadable field   label is null (occluded / out of frame); correct behaviour is to NOT accept
field_accuracy     accepted AND exactly correct / readable fields
raw_accuracy       best raw engine hypothesis exactly correct / readable (gate-independent engine skill)
coverage           accepted / readable
accepted_precision correct / accepted (readable fields only)
confident_incorrect  (accepted-but-wrong on readable + accepted on unreadable) / all labelled fields
missing_rate       NOT_DETECTED or NO_SCREEN / readable
record_accuracy    images where every readable field is accepted+correct and no unreadable field is accepted
CER                character edit distance(raw, label) / len(label), averaged over readable fields
ECE / Brier        confidence vs raw correctness (does a score of 0.9 mean 90% correct?)
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from ..data.manifest import Sample
from ..geometry.screen import corner_error, quad_iou
from ..layout import LayoutSpec
from ..types import FieldStatus, RecordResult
from ..validate.normalize import normalize


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def field_rows(sample: Sample, rec: RecordResult, layout: LayoutSpec) -> list[dict[str, Any]]:
    rows = []
    cap = sample.capture or {}
    for spec in layout.fields:
        if spec.name not in sample.labels:
            continue  # unlabelled: excluded from scoring
        gt = sample.labels[spec.name]
        fr = rec.fields[spec.name]
        readable = gt is not None
        gt_n = normalize(gt, spec.kind) if readable else None
        raw_n = normalize(fr.raw_text, spec.kind) if fr.raw_text is not None else ""
        accepted = fr.status == FieldStatus.ACCEPTED
        rows.append({
            "sample_id": sample.sample_id, "session_id": sample.session_id,
            "family": sample.interface_family, "field": spec.name, "kind": spec.kind,
            "numeric": spec.is_numeric, "readable": readable, "gt": gt_n,
            "status": fr.status.value, "accepted": accepted, "pred": fr.value, "raw": raw_n,
            "conf": fr.confidence, "raw_conf": fr.raw_confidence,
            "correct": bool(accepted and readable and fr.value == gt_n),
            "raw_correct": bool(readable and raw_n == gt_n),
            "cer": (min(1.0, levenshtein(raw_n, gt_n) / max(len(gt_n), 1)) if readable else None),
            "text_px": (cap.get("text_px") or {}).get(spec.name),
            "visible_frac": (cap.get("visible_frac") or {}).get(spec.name),
            "tags": list(sample.tags),
            "latency_ms": fr.latency_ms,
        })
    return rows


def calibration(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    if len(conf) == 0:
        return {"ece": None, "brier": None, "bins": []}
    conf = np.clip(conf.astype(float), 0, 1)
    correct = correct.astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece, bins = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.sum() == 0:
            continue
        acc, mc = float(correct[m].mean()), float(conf[m].mean())
        ece += m.mean() * abs(acc - mc)
        bins.append({"lo": round(float(lo), 2), "hi": round(float(hi), 2), "n": int(m.sum()),
                     "mean_conf": round(mc, 4), "accuracy": round(acc, 4)})
    return {"ece": round(float(ece), 4), "brier": round(float(((conf - correct) ** 2).mean()), 4), "bins": bins}


def percentiles(xs: Iterable[float]) -> dict[str, float | None]:
    a = np.asarray(list(xs), float)
    if a.size == 0:
        return {"p50": None, "p95": None, "p99": None, "mean": None, "n": 0}
    return {"p50": round(float(np.percentile(a, 50)), 2), "p95": round(float(np.percentile(a, 95)), 2),
            "p99": round(float(np.percentile(a, 99)), 2), "mean": round(float(a.mean()), 2), "n": int(a.size)}


def _safe(n: float, d: float) -> float | None:
    return round(n / d, 4) if d else None


def field_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    readable = [r for r in rows if r["readable"]]
    unreadable = [r for r in rows if not r["readable"]]
    acc_read = [r for r in readable if r["accepted"]]
    n_ci = sum(1 for r in acc_read if not r["correct"]) + sum(1 for r in unreadable if r["accepted"])
    status = defaultdict(int)
    for r in readable:
        status[r["status"]] += 1
    out = {
        "fields_labelled": len(rows), "fields_readable": len(readable), "fields_unreadable": len(unreadable),
        "field_accuracy": _safe(sum(r["correct"] for r in readable), len(readable)),
        "raw_accuracy": _safe(sum(r["raw_correct"] for r in readable), len(readable)),
        "coverage": _safe(len(acc_read), len(readable)),
        "accepted_precision": _safe(sum(r["correct"] for r in acc_read), len(acc_read)),
        "confident_incorrect_rate": _safe(n_ci, len(rows)),
        "confident_incorrect_count": n_ci,
        "unreadable_accepted_rate": _safe(sum(r["accepted"] for r in unreadable), len(unreadable)),
        "missing_rate": _safe(status["not_detected"] + status["no_screen"], len(readable)),
        "mean_cer": (round(float(np.mean([r["cer"] for r in readable])), 4) if readable else None),
        "status_counts_readable": dict(status),
    }
    with_conf = [r for r in readable if r["raw_conf"] is not None]
    out["calibration_raw"] = calibration(np.array([r["raw_conf"] for r in with_conf]),
                                         np.array([r["raw_correct"] for r in with_conf]))
    out["calibration"] = calibration(np.array([r["conf"] for r in with_conf]),
                                     np.array([r["raw_correct"] for r in with_conf]))
    return out


def compute_metrics(samples: list[Sample], records: list[RecordResult], layouts: dict[str, LayoutSpec],
                    timings: list[dict[str, float]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    rec_ok = []
    screen_iou, screen_err, screen_found = [], [], []
    for s, r in zip(samples, records):
        fr = field_rows(s, r, layouts[s.layout_id])
        rows.extend(fr)
        rec_ok.append(all((x["correct"] if x["readable"] else not x["accepted"]) for x in fr))
        if s.quad is not None and r.screen is not None and r.screen.method not in ("oracle", "fixed", "rectified"):
            found = r.screen.quad is not None
            screen_found.append(found)
            if found:
                screen_iou.append(quad_iou(r.screen.quad, s.quad))
                screen_err.append(corner_error(r.screen.quad, s.quad))
    m: dict[str, Any] = {"records": len(records),
                         "record_accuracy": _safe(sum(rec_ok), len(rec_ok)),
                         **field_metrics(rows)}
    m["numeric"] = _subset(rows, lambda r: r["numeric"])
    m["text"] = _subset(rows, lambda r: not r["numeric"])
    m["by_kind"] = {k: _subset(rows, lambda r, k=k: r["kind"] == k) for k in sorted({r["kind"] for r in rows})}
    m["by_family"] = {k: _subset(rows, lambda r, k=k: r["family"] == k) for k in sorted({r["family"] for r in rows})}
    m["by_text_px"] = {}
    for lo, hi in [(0, 8), (8, 12), (12, 16), (16, 24), (24, 1e9)]:
        key = f"{lo}-{hi if hi < 1e9 else 'inf'}px"
        sub = _subset(rows, lambda r, lo=lo, hi=hi: r["text_px"] is not None and lo <= r["text_px"] < hi)
        if sub["fields_readable"]:
            m["by_text_px"][key] = sub
    tags = sorted({t for r in rows for t in r["tags"]})
    m["by_tag"] = {t: _subset(rows, lambda r, t=t: t in r["tags"]) for t in tags}
    m["by_tag"]["(none)"] = _subset(rows, lambda r: not r["tags"])
    if screen_found:
        m["screen_detection"] = {
            "n": len(screen_found), "found_rate": _safe(sum(screen_found), len(screen_found)),
            "iou_mean": round(float(np.mean(screen_iou)), 4) if screen_iou else None,
            "iou_ge_0.95_rate": _safe(sum(i >= 0.95 for i in screen_iou), len(screen_found)),
            "corner_err_median": round(float(np.median(screen_err)), 5) if screen_err else None,
        }
    stage_keys = sorted({k for t in timings for k in t})
    m["latency_ms"] = {k: percentiles(t[k] for t in timings if k in t) for k in stage_keys}
    m["field_latency_ms"] = percentiles(r["latency_ms"] for r in rows)
    return m, rows


def _subset(rows: list[dict[str, Any]], pred: Any) -> dict[str, Any]:
    sub = [r for r in rows if pred(r)]
    readable = [r for r in sub if r["readable"]]
    acc = [r for r in readable if r["accepted"]]
    n_ci = sum(1 for r in acc if not r["correct"]) + sum(1 for r in sub if not r["readable"] and r["accepted"])
    return {"fields_readable": len(readable),
            "field_accuracy": _safe(sum(r["correct"] for r in readable), len(readable)),
            "raw_accuracy": _safe(sum(r["raw_correct"] for r in readable), len(readable)),
            "coverage": _safe(len(acc), len(readable)),
            "confident_incorrect_rate": _safe(n_ci, len(sub))}


@dataclass
class BootstrapResult:
    delta: float
    lo: float
    hi: float
    n_clusters: int

    def to_dict(self) -> dict[str, float]:
        return {"delta": round(self.delta, 4), "ci_lo": round(self.lo, 4), "ci_hi": round(self.hi, 4),
                "n_clusters": self.n_clusters}


def paired_cluster_bootstrap(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]], key: str = "correct",
                             cluster: str = "session_id", n_boot: int = 2000, seed: int = 0,
                             readable_only: bool = True, alpha: float = 0.05) -> BootstrapResult:
    """CI for mean(b[key]) - mean(a[key]), resampling whole sessions (frames are correlated)."""
    def index(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
        return {(r["sample_id"], r["field"]): r for r in rows if r["readable"] or not readable_only}
    ia, ib = index(rows_a), index(rows_b)
    keys = sorted(set(ia) & set(ib))
    if not keys:
        return BootstrapResult(float("nan"), float("nan"), float("nan"), 0)
    clusters: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for k in keys:
        clusters[ia[k][cluster]].append((float(ia[k][key]), float(ib[k][key])))
    names = sorted(clusters)
    sums = np.array([[sum(a for a, _ in clusters[c]), sum(b for _, b in clusters[c]), len(clusters[c])]
                     for c in names])
    delta = (sums[:, 1].sum() - sums[:, 0].sum()) / sums[:, 2].sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(names), size=(n_boot, len(names)))
    s = sums[idx]  # (n_boot, n_clusters, 3)
    d = (s[:, :, 1].sum(1) - s[:, :, 0].sum(1)) / s[:, :, 2].sum(1)
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return BootstrapResult(float(delta), float(lo), float(hi), len(names))


def choose_threshold(rows: list[dict[str, Any]], target_precision: float, min_support: int = 30) -> float | None:
    """Smallest confidence threshold whose accepted precision on ``rows`` meets the target.

    Must be fitted on a selection split (train/val), never on a test split.
    Only well-formed reads are considered (format failures are rejected regardless).
    """
    cand = [(r["conf"], r["raw_correct"]) for r in rows
            if r["readable"] and r["conf"] is not None and r["status"] in ("accepted", "low_confidence")]
    if len(cand) < min_support:
        return None
    cand.sort(key=lambda t: -t[0])
    best = None
    n_ok = 0
    for i, (c, ok) in enumerate(cand, 1):
        n_ok += ok
        if i >= min_support and n_ok / i >= target_precision:
            best = c
    return None if best is None else float(best) if not math.isnan(best) else None
