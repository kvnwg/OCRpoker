import numpy as np
import pytest

from visrec.physical.alignment import AlignmentError, BlockSchedule, fit_alignment, select_frames


def _observe(sched, c, rate, fps, dur, p_decode, rng, wrong=0.0):
    t_all = np.arange(0, dur * fps) / fps
    obs_t, obs_c = [], []
    for t in t_all:
        tau = (t - c) / rate
        j = int(np.floor(tau / sched.interval_s))
        if 0 <= j < sched.steps and rng.random() < p_decode:
            ph = tau / sched.interval_s - j
            if 0.03 < ph < 0.97:
                code = sched.code_at(j)
                if rng.random() < wrong:   # a misread from an adjacent slide
                    code = sched.code_at(min(j + 1, sched.steps - 1))
                obs_t.append(t); obs_c.append(code)
    return t_all, obs_t, obs_c


def _truth(sched, c, rate, t):
    tau = (t - c) / rate
    j = int(np.floor(tau / sched.interval_s))
    return j, tau / sched.interval_s - j


@pytest.mark.parametrize("c,rate,cycles", [(7.3, 1.0, 5), (2.1, 1.00005, 30), (0.4, 0.99995, 1)])
def test_alignment_recovers_schedule_with_cycles_and_drift(c, rate, cycles):
    rng = np.random.default_rng(1)
    sched = BlockSchedule("b", list(range(100, 112)), steps=12 * cycles, interval_s=2.0)
    dur = c + sched.steps * 2.0 * rate + 2
    t_all, ot, oc = _observe(sched, c, rate, 30.0, dur, 0.5, rng)
    al = fit_alignment(ot, oc, sched)
    assert al.method == "boundaries" and al.agreement == 1.0
    assert abs(al.c - c) < 0.02 and abs(al.r - rate) < 1e-3
    for t in t_all[::11]:
        j, ph = _truth(sched, c, rate, t)
        if 0 <= j < sched.steps and 0.05 < ph < 0.95:
            assert al.locate(float(t))[0] == j


def test_alignment_tolerates_misreads_and_reports_them():
    rng = np.random.default_rng(2)
    sched = BlockSchedule("b", list(range(10, 30)), steps=40, interval_s=2.0)
    _, ot, oc = _observe(sched, 3.0, 1.0, 30.0, 90, 0.6, rng, wrong=0.03)
    al = fit_alignment(ot, oc, sched)
    assert abs(al.c - 3.0) < 0.02 and abs(al.r - 1.0) < 1e-3
    assert 0.9 < al.agreement < 1.0      # misreads are visible in the agreement rate, not hidden


def test_alignment_needs_decodes():
    sched = BlockSchedule("b", [1, 2, 3], steps=3, interval_s=2.0)
    with pytest.raises(AlignmentError):
        fit_alignment([0.1], [1], sched)
    with pytest.raises(AlignmentError):
        fit_alignment([0.1, 0.2, 0.3], [9, 9, 9], sched)   # codes not in this block


def test_playback_log_times_and_skipped_steps():
    # step 3 was never shown (browser stall): zero-length in the log, never located
    L = [0.0, 2.0, 4.0, 6.5, 6.5, 8.5, 10.5]
    sched = BlockSchedule("b", [1, 2, 3, 4, 5, 6, 7], steps=7, interval_s=2.0, page_times=L)
    rng = np.random.default_rng(3)
    ot, oc = [], []
    for t in np.arange(0, 14, 1 / 30):
        tau = t - 1.0
        j = int(np.searchsorted(L, tau, side="right") - 1)
        if 0 <= j < 7 and rng.random() < 0.7:
            ot.append(t); oc.append(sched.code_at(j))
    al = fit_alignment(ot, oc, sched)
    assert abs(al.c - 1.0) < 0.05 and al.agreement == 1.0
    assert al.locate(1.0 + 7.0)[0] == 4 and al.locate(1.0 + 5.0)[0] == 2


def test_select_frames_respects_guard_and_phases():
    sched = BlockSchedule("b", [1, 2, 3, 4], steps=4, interval_s=2.0)
    rng = np.random.default_rng(4)
    t_all, ot, oc = _observe(sched, 1.0, 1.0, 30.0, 10.0, 1.0, rng)
    al = fit_alignment(ot, oc, sched)
    sel = select_frames(al, list(t_all), guard_s=0.25, phases=[0.3, 0.5, 0.7])
    assert sorted(sel) == [0, 1, 2, 3]
    for j, idxs in sel.items():
        assert len(idxs) == 3
        for i in idxs:
            jj, ph = al.locate(float(t_all[i]))
            assert jj == j and 0.125 <= ph <= 0.875
