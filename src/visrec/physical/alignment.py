"""Align prerecorded video frames to the timed playback schedule of a deck block.

Model: the slideshow shows step j during page time [L_j, L_{j+1}) (nominal L_j = j * T, or the
times from the downloaded playback log). Video time t and page time are related by
``t = c + r * L`` (c: offset, r: clock-rate ratio, ~1; drift between phone and computer clocks).

Fitting uses only frames whose slide code was decoded from the markers:

1. coarse offset by voting (repeated slides in cycling playlists make single frames ambiguous);
2. each decoded frame is assigned to the nearest compatible step;
3. step *boundaries* (last frame of step j-1 next to first frame of step j) give precise
   (t, L_j) pairs; c and r are fitted on them with outlier rejection (fallback: midpoints).

Every frame, decoded or not, can then be located (step, phase in [0, 1)). Frames close to a
slide change (``guard``) are never used. The agreement rate between decoded codes and the fitted
schedule is reported so a bad alignment is visible, never silently used.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class BlockSchedule:
    name: str
    items: list[int]                       # slide codes in playback order (one cycle)
    steps: int                             # total steps = cycles * len(items)
    interval_s: float
    page_times: list[float] | None = None  # logged start time of each step (s from block start)

    def __post_init__(self) -> None:
        if self.page_times is not None and len(self.page_times) < self.steps:
            raise ValueError(f"{self.name}: playback log has {len(self.page_times)} steps, expected {self.steps}")
        L = list(self.page_times[: self.steps]) if self.page_times else [j * self.interval_s for j in range(self.steps)]
        self._L = np.asarray(L + [L[-1] + self.interval_s], float)
        self._occ: dict[int, np.ndarray] = {}
        idx = np.arange(self.steps)
        codes = np.asarray(self.items)[idx % len(self.items)]
        for c in set(self.items):
            self._occ[c] = idx[codes == c]

    def code_at(self, step: int) -> int:
        return self.items[step % len(self.items)]

    def start(self, j: int) -> float:
        return float(self._L[j])

    def length(self, j: int) -> float:
        return float(self._L[j + 1] - self._L[j])

    def occurrences(self, code: int) -> np.ndarray:
        return self._occ.get(code, np.empty(0, int))


@dataclass
class Alignment:
    block: str
    c: float                     # video time of page time 0 (block start)
    r: float                     # video seconds per page second
    method: str                  # boundaries | midpoints
    n_obs: int
    n_assigned: int
    n_boundaries: int
    resid_s: float | None        # median |residual| of the boundary fit
    agreement: float | None      # decoded frames (inside the guard band) matching the schedule
    n_checked: int = 0
    schedule: BlockSchedule | None = field(default=None, repr=False)

    def locate(self, t: float) -> tuple[int | None, float | None]:
        s = self.schedule
        tau = (t - self.c) / self.r
        j = bisect.bisect_right(s._L, tau) - 1
        if j < 0 or j >= s.steps:
            return None, None
        return j, float((tau - s._L[j]) / (s._L[j + 1] - s._L[j]))

    def video_span(self) -> tuple[float, float]:
        s = self.schedule
        return self.c + self.r * float(s._L[0]), self.c + self.r * float(s._L[-1])

    def to_dict(self) -> dict[str, Any]:
        return {"block": self.block, "c_s": round(self.c, 4), "rate": round(self.r, 7), "method": self.method,
                "n_obs": self.n_obs, "n_assigned": self.n_assigned, "n_boundaries": self.n_boundaries,
                "resid_s": None if self.resid_s is None else round(self.resid_s, 4),
                "agreement": None if self.agreement is None else round(self.agreement, 4),
                "n_checked": self.n_checked}


class AlignmentError(RuntimeError):
    pass


def fit_alignment(obs_t: list[float], obs_code: list[int], sched: BlockSchedule, guard_s: float = 0.25,
                  min_obs: int = 3) -> Alignment:
    t = np.asarray(obs_t, float)
    code = np.asarray(obs_code, int)
    keep = np.array([len(sched.occurrences(int(c))) > 0 for c in code], bool) if len(code) else np.zeros(0, bool)
    t, code = t[keep], code[keep]
    if len(t) < min_obs:
        raise AlignmentError(f"{sched.name}: only {len(t)} decoded frames from this block")
    order = np.argsort(t)
    t, code = t[order], code[order]

    # 1. coarse offset by voting over all (frame, compatible step) pairs, assuming r = 1
    votes = []
    for ti, ci in zip(t, code):
        for j in sched.occurrences(int(ci)):
            votes.append(ti - (sched.start(j) + 0.5 * sched.length(j)))
    votes = np.asarray(votes)
    T = sched.interval_s
    bins = np.floor(votes / (T / 2)).astype(np.int64)
    uniq, counts = np.unique(bins, return_counts=True)
    score = {u: c for u, c in zip(uniq.tolist(), counts.tolist())}
    best = max(sorted(score), key=lambda u: score[u] + score.get(u - 1, 0) + score.get(u + 1, 0))
    sel = votes[(bins >= best - 1) & (bins <= best + 1)]
    c0 = float(np.median(sel))

    # 2. assign each decoded frame to its nearest compatible step
    steps = np.full(len(t), -1)
    for i, (ti, ci) in enumerate(zip(t, code)):
        occ = sched.occurrences(int(ci))
        mids = c0 + sched._L[occ] + 0.5 * (sched._L[occ + 1] - sched._L[occ])
        k = int(np.argmin(np.abs(mids - ti)))
        if abs(mids[k] - ti) <= 0.75 * sched.length(int(occ[k])):
            steps[i] = int(occ[k])
    a = steps >= 0
    if a.sum() < min_obs:
        raise AlignmentError(f"{sched.name}: decoded frames do not fit the schedule")
    ta, ja = t[a], steps[a]

    # 3. boundary events between RUNS (>= 2 consecutive frames each side) of consecutive steps;
    #    an isolated misread frame can therefore never create a boundary
    dt = float(np.median(np.diff(ta))) if len(ta) > 1 else 0.0
    max_gap = max(4.5 * dt, 0.05)
    runs: list[list[int]] = []
    for k in range(len(ta)):
        if runs and ja[runs[-1][-1]] == ja[k]:
            runs[-1].append(k)
        else:
            runs.append([k])
    bt, bL = [], []
    for A, B in zip(runs, runs[1:]):
        ka, kb = A[-1], B[0]
        if len(A) >= 2 and len(B) >= 2 and ja[kb] == ja[ka] + 1 and 0 < ta[kb] - ta[ka] <= max_gap:
            bt.append(0.5 * (ta[ka] + ta[kb])); bL.append(sched.start(int(ja[kb])))
    method, resid = "midpoints", None
    if len(bt) >= 3 and (max(bL) - min(bL)) > 0:
        x, y = np.asarray(bL), np.asarray(bt)
        m = np.ones(len(x), bool)
        for _ in range(3):
            r, c = np.polyfit(x[m], y[m], 1) if m.sum() >= 2 else (1.0, float(np.median(y - x)))
            res = y - (c + r * x)
            mad = float(np.median(np.abs(res[m]))) if m.any() else 0.0
            m = np.abs(res) <= max(3.0 * 1.4826 * mad, 0.5 * max_gap)
        r, c = (np.polyfit(x[m], y[m], 1) if m.sum() >= 2 else (1.0, float(np.median(y - x))))
        resid, method = float(np.median(np.abs(y[m] - (c + r * x[m])))), "boundaries"
        if not 0.98 < r < 1.02:  # > 2% clock-rate error is not plausible: refuse the fit
            r, c, method, resid = 1.0, float(np.median(y - x)), "boundaries_offset_only", None
    else:
        mids = np.array([sched.start(int(j)) + 0.5 * sched.length(int(j)) for j in ja])
        r, c = 1.0, float(np.median(ta - mids))
    al = Alignment(sched.name, float(c), float(r), method, int(len(t)), int(a.sum()), len(bt), resid, None,
                   schedule=sched)

    # 4. agreement of decoded frames with the fitted schedule (inside the guard band)
    n_ok = n_chk = 0
    for ti, ci in zip(t, code):
        j, ph = al.locate(float(ti))
        if j is None:
            continue
        g = guard_s / max(sched.length(j) * al.r, 1e-6)
        if g <= ph <= 1 - g:
            n_chk += 1
            n_ok += int(sched.code_at(j) == int(ci))
    al.n_checked, al.agreement = n_chk, (n_ok / n_chk if n_chk else None)
    return al


def guard_phase(al: Alignment, step: int, guard_s: float) -> float:
    return guard_s / max(al.schedule.length(step) * al.r, 1e-6)


def select_frames(al: Alignment, frame_times: list[float], guard_s: float, phases: list[float]) -> dict[int, list[int]]:
    """For every step, the frame indices nearest to the target ``phases`` (inside the guard band).

    Selection looks only at timing, never at whether markers were decoded, so hard frames
    (blur, glare) are not filtered out of the dataset.
    """
    by_step: dict[int, list[tuple[float, int]]] = {}
    for i, ti in enumerate(frame_times):
        j, ph = al.locate(float(ti))
        if j is None:
            continue
        g = guard_phase(al, j, guard_s)
        if g <= ph <= 1 - g:
            by_step.setdefault(j, []).append((ph, i))
    out: dict[int, list[int]] = {}
    for j, cand in by_step.items():
        chosen: list[int] = []
        for target in phases:
            ph, i = min(cand, key=lambda x: abs(x[0] - target))
            if i not in chosen:
                chosen.append(i)
        out[j] = sorted(chosen)
    return out
