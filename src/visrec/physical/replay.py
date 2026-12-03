"""Real-time replay of a prerecorded video with a skip-to-latest drop policy, plus stability metrics.

Frames are fed at the video's native frame rate (its presentation timestamps). The recogniser
takes the newest available frame whenever it is free; every frame it never takes is DROPPED.

clock="wall"     (default) a producer thread decodes and publishes each frame at its timestamp on
                 the wall clock; the consumer processes concurrently (decoding competes for CPU,
                 as it would in a combined capture+recognition process). Takes as long as the video.
clock="virtual"  deterministic: processing times are measured for real, arrivals follow the video
                 timestamps on a simulated clock, decoding cost is excluded. Fast; for analysis/CI.

Live camera input is out of scope (offline research system): "camera connection stability" is
therefore reported as not applicable.
"""
from __future__ import annotations

import math
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ..eval.metrics import percentiles
from ..eval.profiler import ResourceSampler

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

SEALED = object()     # returned by a process function for frames it must not recognise (sealed content)

NOT_APPLICABLE_CAMERA = ("not_applicable: offline replay of prerecorded files; live camera input is out of "
                         "scope for this research system")


@dataclass
class Processed:
    index: int
    t_video: float          # frame timestamp (s)
    arrival: float          # when it became available (s, replay clock)
    start: float
    end: float
    rss_mb: float | None
    result: Any = None
    error: str | None = None

    @property
    def latency_ms(self) -> float:
        return (self.end - self.start) * 1000.0


@dataclass
class ReplayResult:
    clock: str
    fps: float
    frames_total: int
    processed: list[Processed]
    duration_s: float
    decode_lag_ms: list[float] = field(default_factory=list)
    crashed: str | None = None
    resources: dict[str, Any] = field(default_factory=dict)
    t0_video: float = 0.0            # timestamp of the first frame (Processed.t_video is absolute)


class _LatestSlot:
    def __init__(self) -> None:
        self.cv = threading.Condition()
        self.item: Any = None
        self.closed = False
        self.overwritten = 0

    def put(self, item: Any) -> None:
        with self.cv:
            if self.item is not None:
                self.overwritten += 1
            self.item = item
            self.cv.notify()

    def take(self) -> Any:
        with self.cv:
            while self.item is None and not self.closed:
                self.cv.wait()
            it, self.item = self.item, None
            return it

    def close(self) -> None:
        with self.cv:
            self.closed = True
            self.cv.notify_all()


def _frames(path: str | Path, max_frames: int | None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"could not open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    try:
        i, last = 0, -1.0
        while max_frames is None or i < max_frames:
            ok, img = cap.read()
            if not ok:
                break
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not ts > last:          # missing / non-monotonic timestamps -> index / fps
                ts = i / fps
            last = ts
            yield i, ts, img, fps
            i += 1
    finally:
        cap.release()


def replay(path: str | Path, process: Callable[[np.ndarray, int, float], Any], clock: str = "wall",
           max_frames: int | None = None, timeline_interval_s: float = 1.0) -> ReplayResult:
    if clock not in ("wall", "virtual"):
        raise ValueError("clock must be wall|virtual")
    sampler = ResourceSampler(timeline_interval_s=timeline_interval_s)
    with sampler:   # memory is sampled by the sampler thread: the consumer never scans processes itself
        res = (_replay_wall if clock == "wall" else _replay_virtual)(path, process, max_frames,
                                                                     lambda: sampler.last_rss_mb)
    res.resources = sampler.report() | {"timeline": sampler.timeline[-5000:]}
    return res


def _run(process: Callable, img: np.ndarray, i: int, ts: float) -> tuple[Any, str | None]:
    try:
        return process(img, i, ts), None
    except Exception as e:  # counted, never fatal: stability metrics need to see it
        return None, f"{type(e).__name__}: {e}"


def _replay_wall(path: str | Path, process: Callable, max_frames: int | None,
                 rss: Callable[[], float | None] = lambda: None) -> ReplayResult:
    slot = _LatestSlot()
    meta = {"n": 0, "fps": 0.0, "lag": [], "error": None}
    t0 = time.perf_counter() + 0.25

    def producer() -> None:
        try:
            ts0 = None
            for i, ts, img, fps in _frames(path, max_frames):
                ts0 = ts if ts0 is None else ts0
                target = t0 + (ts - ts0)
                now = time.perf_counter()
                if now < target:
                    time.sleep(target - now)
                arrival = time.perf_counter()
                meta["lag"].append((arrival - target) * 1000.0)
                meta["n"], meta["fps"], meta["ts0"] = i + 1, fps, ts0
                slot.put((i, ts, arrival - t0 + ts0, img))
        except Exception as e:
            meta["error"] = f"{type(e).__name__}: {e}"
        finally:
            slot.close()

    th = threading.Thread(target=producer, daemon=True)
    th.start()
    done: list[Processed] = []
    crashed = None
    try:
        while True:
            it = slot.take()
            if it is None:
                break
            i, ts, arrival, img = it
            ts0 = meta.get("ts0") or 0.0
            start = time.perf_counter() - t0 + ts0
            result, err = _run(process, img, i, ts)
            end = time.perf_counter() - t0 + ts0
            done.append(Processed(i, ts, arrival, start, end, rss(), result, err))
    except BaseException as e:  # pragma: no cover - interrupted run
        crashed = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"
    th.join(timeout=5)
    if meta["error"]:
        crashed = (crashed or "") + f"decoder: {meta['error']}"
    return ReplayResult("wall", float(meta["fps"]), int(meta["n"]), done, time.perf_counter() - t0,
                        meta["lag"], crashed, t0_video=float(meta.get("ts0") or 0.0))


def _replay_virtual(path: str | Path, process: Callable, max_frames: int | None,
                    rss: Callable[[], float | None] = lambda: None) -> ReplayResult:
    done: list[Processed] = []
    free_at = -math.inf
    pending: tuple[int, float, np.ndarray] | None = None
    n, fps, ts0 = 0, 0.0, None

    def take(it: tuple[int, float, np.ndarray], start: float) -> float:
        i, ts, img = it
        w0 = time.perf_counter()
        result, err = _run(process, img, i, ts)
        lat = time.perf_counter() - w0
        done.append(Processed(i, ts, ts, start, start + lat, rss(), result, err))
        return start + lat

    for i, ts, img, fps in _frames(path, max_frames):
        ts0 = ts if ts0 is None else ts0
        n = i + 1
        if pending is not None and free_at <= ts:
            free_at = take(pending, max(free_at, pending[1]))
            pending = None
        pending = (i, ts, img)            # an older pending frame is overwritten = dropped
        if free_at <= ts:
            free_at = take(pending, ts)
            pending = None
    if pending is not None:
        free_at = take(pending, max(free_at, pending[1]))
    duration = max([p.end for p in done] + [0.0]) - (ts0 or 0.0)
    return ReplayResult("virtual", float(fps), n, done, duration, t0_video=float(ts0 or 0.0))


# ----------------------------------------------------------------------------- metrics
def _slope_per_10min(t_s: list[float], y: list[float]) -> float | None:
    if len(t_s) < 3 or (max(t_s) - min(t_s)) < 1e-6:
        return None
    k, _ = np.polyfit(np.asarray(t_s) / 600.0, np.asarray(y, float), 1)
    return float(k)


def replay_metrics(res: ReplayResult, scores: dict[int, tuple[int, int]] | None = None,
                   window_s: float = 600.0) -> dict[str, Any]:
    """Throughput, drops, latency, staleness and per-window stability.

    ``scores`` maps processed frame index -> (fields scored, fields correct) for frames with ground
    truth (development data inside the guard band only).
    """
    taken = res.processed
    P = [p for p in taken if p.result is not SEALED]      # sealed frames are skipped, never recognised
    n_sealed = len(taken) - len(P)
    scores = scores or {}
    n_proc = len(P)
    lat = [p.latency_ms for p in P]

    def n_fields(p: Processed) -> int:
        f = getattr(p.result, "fields", None)
        return len(f) if f else 0
    # latency per field: robust to the content mix (slides differ in their number of fields)
    lpf = [(rel_t, p.latency_ms / n_fields(p)) for p in P if n_fields(p) for rel_t in [p.t_video - res.t0_video]]
    stale = [(p.start - p.arrival) * 1000.0 for p in P]
    e2e = [(p.end - p.arrival) * 1000.0 for p in P]
    errors = [p for p in P if p.error]
    span = max(1e-9, (P[-1].t_video - P[0].t_video) if len(P) > 1 else 0.0)
    rel = lambda p: p.t_video - res.t0_video
    out: dict[str, Any] = {
        "clock": res.clock, "fps_native": round(res.fps, 3), "frames_total": res.frames_total,
        "frames_processed": n_proc, "frames_dropped": res.frames_total - len(taken),
        "frames_sealed_skipped": n_sealed,
        "drop_rate": round((res.frames_total - len(taken)) / max(res.frames_total - n_sealed, 1), 4)
        if res.frames_total else None,
        "drop_policy": "skip_to_latest", "processed_fps": round(n_proc / span, 3) if n_proc > 1 else None,
        "latency_ms": percentiles(lat), "staleness_ms": percentiles(stale), "end_to_end_ms": percentiles(e2e),
        "decode_lag_ms": percentiles(res.decode_lag_ms) if res.decode_lag_ms else None,
        "exceptions": len(errors), "exception_examples": sorted({p.error for p in errors})[:5],
        "crashed": res.crashed, "replay_wall_s": round(res.duration_s, 2),
        "camera_connection_stability": NOT_APPLICABLE_CAMERA,
        "resources": {k: v for k, v in res.resources.items() if k != "timeline"},
    }
    if res.clock == "wall" and res.decode_lag_ms:
        late = float(np.mean(np.asarray(res.decode_lag_ms) > 1000.0 / max(res.fps, 1e-6)))
        out["decoder_late_frac"] = round(late, 4)
    sc = [scores.get(p.index) for p in P]
    n_f = sum(s[0] for s in sc if s); n_ok = sum(s[1] for s in sc if s)
    out["scored_frames"] = sum(1 for s in sc if s)
    out["field_accuracy_processed"] = round(n_ok / n_f, 4) if n_f else None
    # windows over video time
    T = max([rel(p) for p in P] + [0.0])
    n_win = max(1, int(math.ceil((T + 1e-9) / window_s)))
    wins = []
    frame_dt = 1.0 / res.fps if res.fps else 0.0
    for w in range(n_win):
        lo, hi = w * window_s, (w + 1) * window_s
        Pw = [p for p in P if lo <= rel(p) < hi]
        arrived = int(round((min(hi, T + frame_dt) - lo) / frame_dt)) if frame_dt else len(Pw)
        sw = [scores.get(p.index) for p in Pw]
        nf = sum(s[0] for s in sw if s); nk = sum(s[1] for s in sw if s)
        rss = [p.rss_mb for p in Pw if p.rss_mb is not None]
        wins.append({"window": w, "t_from_s": lo, "t_to_s": min(hi, T), "frames_arrived_est": arrived,
                     "frames_processed": len(Pw), "latency_ms": percentiles(p.latency_ms for p in Pw),
                     "latency_per_field_ms_p50": percentiles(p.latency_ms / n_fields(p) for p in Pw if n_fields(p))["p50"],
                     "staleness_p95_ms": percentiles((p.start - p.arrival) * 1000 for p in Pw)["p95"],
                     "fields_scored": nf, "error_rate": round(1 - nk / nf, 4) if nf else None,
                     "exceptions": sum(1 for p in Pw if p.error),
                     "rss_mb_mean": round(float(np.mean(rss)), 1) if rss else None,
                     "rss_mb_max": round(float(np.max(rss)), 1) if rss else None})
    out["windows"] = wins
    out["window_s"] = window_s
    tl = res.resources.get("timeline") or []
    t_rss = [rel(p) for p in P if p.rss_mb is not None]
    long_enough = T >= 2 * window_s     # drift needs at least two full windows
    slope = (lambda t, y: _round(_slope_per_10min(t, y))) if long_enough else (lambda t, y: None)
    rss_all = [p.rss_mb for p in P if p.rss_mb is not None]
    err_w = [(w["t_from_s"], w["error_rate"]) for w in wins if w["error_rate"] is not None]
    out["stability"] = {
        "latency_ms_slope_per_10min": slope([rel(p) for p in P], lat),
        "latency_per_field_ms_slope_per_10min": slope([x[0] for x in lpf], [x[1] for x in lpf]),
        "latency_p50_first_last_window": [wins[0]["latency_ms"]["p50"], wins[-1]["latency_ms"]["p50"]],
        "rss_mb_slope_per_10min": slope(t_rss, rss_all),
        "rss_mb_first_last_window": [wins[0]["rss_mb_mean"], wins[-1]["rss_mb_mean"]],
        "error_rate_slope_per_10min": (_round(_slope_per_10min([e[0] for e in err_w], [e[1] for e in err_w]))
                                       if long_enough and len(err_w) >= 3 else None),
        "drift_computed": long_enough,
        "error_rate_by_window": [w["error_rate"] for w in wins],
        "exceptions_total": len(errors), "crashed": bool(res.crashed),
        "cpu_timeline_samples": len(tl),
        "note": ("slopes are least-squares fits over the recording, computed only when it spans >= 2 windows "
                 "(error-rate trend: >= 3 windows with scored frames); judging drift needs owner-set thresholds"),
    }
    return out


def _round(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(x, nd)
