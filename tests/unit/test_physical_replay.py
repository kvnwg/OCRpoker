import time

import cv2
import numpy as np
import pytest

from visrec.physical.replay import NOT_APPLICABLE_CAMERA, replay, replay_metrics


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    p = tmp_path_factory.mktemp("v") / "clip.mp4"
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(30):                       # 3.0 s at 10 fps
        vw.write(np.full((120, 160, 3), (i * 7) % 255, np.uint8))
    vw.release()
    return p


def _proc(delay):
    def f(img, i, t):
        time.sleep(delay)
        if i == 7:
            raise ValueError("boom")
        return i
    return f


def test_virtual_clock_drops_when_slower_than_frame_rate(video):
    fast = replay(video, _proc(0.02), clock="virtual")
    assert fast.frames_total == 30 and len(fast.processed) == 30
    slow = replay(video, _proc(0.25), clock="virtual")
    n = len(slow.processed)
    assert 8 <= n <= 13, n                    # ~1 of every 2.5-3 frames
    idx = [p.index for p in slow.processed]
    assert idx == sorted(idx) and idx[0] == 0  # skip-to-latest never goes back in time
    for a, b in zip(slow.processed, slow.processed[1:]):
        assert b.start >= a.end - 1e-9         # one frame at a time
        assert b.arrival <= b.start + 1e-9


def test_wall_clock_replay_and_metrics(video):
    res = replay(video, _proc(0.18), clock="wall")
    m = replay_metrics(res, {p.index: (2, 1) for p in res.processed}, window_s=1.0)
    assert m["frames_total"] == 30 and 0 < m["frames_dropped"] < 30
    assert m["drop_policy"] == "skip_to_latest" and m["camera_connection_stability"] == NOT_APPLICABLE_CAMERA
    assert m["exceptions"] == (1 if any(p.index == 7 for p in res.processed) else 0)
    assert m["latency_ms"]["p50"] >= 150 and m["staleness_ms"]["p95"] < 250
    assert len(m["windows"]) == 3 and m["field_accuracy_processed"] == 0.5
    assert m["stability"]["drift_computed"] and m["stability"]["latency_ms_slope_per_10min"] is not None
    assert 2.5 <= res.duration_s < 6.0        # real time: as long as the video


def test_short_recordings_do_not_extrapolate_drift(video):
    res = replay(video, _proc(0.0), clock="virtual")
    m = replay_metrics(res, {}, window_s=600.0)
    st = m["stability"]
    assert st["latency_ms_slope_per_10min"] is None and st["rss_mb_slope_per_10min"] is None
    assert st["drift_computed"] is False and m["exceptions"] == 1
