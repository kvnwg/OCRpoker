"""Resource profiling: peak memory and CPU utilisation, including child processes
(Tesseract runs as a subprocess).

GPU / Neural Engine utilisation is NOT measured: macOS exposes it only via
``powermetrics`` (root). Reports say ``not_measured`` rather than guessing.
"""
from __future__ import annotations

import os
import platform
import threading
import time
from dataclasses import dataclass, field
from typing import Any

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


@dataclass
class ResourceSampler:
    interval_s: float = 0.05
    peak_rss_mb: float = 0.0
    samples: int = 0
    # over-time memory/CPU: when set, (t_s, rss_mb, cpu_s) is appended every ``timeline_interval_s``
    timeline_interval_s: float | None = None
    timeline: list[tuple[float, float, float]] = field(default_factory=list)
    last_rss_mb: float | None = None      # most recent sample (read by other threads; never blocks them)
    _next_tl: float = 0.0
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None
    _t0: float = 0.0
    _cpu0: float = 0.0

    def _total_rss(self) -> float:
        p = psutil.Process()
        rss = p.memory_info().rss
        for c in p.children(recursive=True):
            try:
                rss += c.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return rss / 2**20

    def _cpu_time(self) -> float:
        t = os.times()
        return t.user + t.system + t.children_user + t.children_system

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                rss = self._total_rss()
                self.last_rss_mb = rss
                self.peak_rss_mb = max(self.peak_rss_mb, rss)
                self.samples += 1
                if self.timeline_interval_s:
                    now = time.perf_counter() - self._t0
                    if now >= self._next_tl:
                        self.timeline.append((round(now, 3), round(rss, 2), round(self._cpu_time() - self._cpu0, 3)))
                        self._next_tl = now + self.timeline_interval_s
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "ResourceSampler":
        self._t0, self._cpu0 = time.perf_counter(), self._cpu_time()
        if psutil is not None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()
        self.wall_s = time.perf_counter() - self._t0
        self.cpu_s = self._cpu_time() - self._cpu0

    def report(self) -> dict[str, Any]:
        n = os.cpu_count() or 1
        return {
            "peak_rss_mb_incl_children": round(self.peak_rss_mb, 1) if psutil else "not_measured (pip install psutil)",
            "wall_s": round(self.wall_s, 2),
            "cpu_s": round(self.cpu_s, 2),
            "cpu_util_cores": round(self.cpu_s / self.wall_s, 3) if self.wall_s else None,
            "cpu_util_pct_of_machine": round(100 * self.cpu_s / self.wall_s / n, 1) if self.wall_s else None,
            "gpu_util": "not_measured",
            "rss_sampling_interval_s": self.interval_s,
            "note": "peak RSS is sampled; short-lived subprocess spikes between samples can be missed",
        } | ({"timeline_samples": len(self.timeline), "timeline_interval_s": self.timeline_interval_s}
             if self.timeline_interval_s else {})


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
        "python": platform.python_version(), "cpu_count": os.cpu_count(),
    }
    if psutil is not None:
        info["memory_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    try:
        import cv2, numpy
        info["opencv"] = cv2.__version__; info["numpy"] = numpy.__version__
    except Exception:
        pass
    try:
        import onnxruntime
        info["onnxruntime"] = onnxruntime.__version__
        info["onnxruntime_providers"] = onnxruntime.get_available_providers()
    except Exception:
        pass
    return info
