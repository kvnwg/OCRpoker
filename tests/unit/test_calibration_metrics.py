import numpy as np
import pytest

from visrec.eval.metrics import (calibration, choose_threshold, field_metrics, levenshtein,
                                 paired_cluster_bootstrap)
from visrec.eval.failures import categorize, error_shape
from visrec.validate.calibration import Calibrator, HistogramCalibrator, PlattCalibrator


def test_levenshtein():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein("1,234", "1,234") == 0


def test_ece_perfect_and_bad():
    conf = np.array([0.9] * 10)
    assert calibration(conf, np.array([1] * 9 + [0]))["ece"] == pytest.approx(0.0, abs=1e-9)
    assert calibration(conf, np.zeros(10))["ece"] == pytest.approx(0.9)


def test_platt_monotone_and_improves(tmp_path):
    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 1, 2000)
    correct = rng.uniform(0, 1, 2000) < raw ** 3  # overconfident engine
    cal = PlattCalibrator.fit(raw, correct)
    out = cal.transform_many(np.linspace(0.01, 0.99, 50))
    assert np.all(np.diff(out) >= 0)
    assert calibration(cal.transform_many(raw), correct)["ece"] < calibration(raw, correct)["ece"]
    cal.save(tmp_path / "c.json")
    assert Calibrator.load(tmp_path / "c.json").transform(0.5) == pytest.approx(cal.transform(0.5))


def test_histogram_calibrator_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    raw = rng.uniform(0, 1, 500); correct = rng.uniform(0, 1, 500) < raw
    cal = HistogramCalibrator.fit(raw, correct)
    cal.save(tmp_path / "h.json")
    assert Calibrator.load(tmp_path / "h.json").transform(0.7) == cal.transform(0.7)


def _row(sid, readable=True, accepted=True, correct=True, raw_correct=None, status=None, conf=0.9, sess="s"):
    return {"sample_id": sid, "session_id": sess, "field": "f", "kind": "integer", "numeric": True,
            "readable": readable, "gt": "1" if readable else None, "accepted": accepted, "correct": correct,
            "raw_correct": correct if raw_correct is None else raw_correct,
            "status": status or ("accepted" if accepted else "low_confidence"), "pred": "1" if correct else "7",
            "raw": "1" if correct else "7", "conf": conf, "raw_conf": conf, "cer": 0.0 if correct else 1.0,
            "tags": [], "text_px": 20}


def test_field_metrics_counts_hallucination_as_confident_incorrect():
    rows = [_row("a"), _row("b", correct=False), _row("c", readable=False, accepted=True, correct=False),
            _row("d", readable=False, accepted=False, correct=False)]
    m = field_metrics(rows)
    assert m["field_accuracy"] == 0.5
    assert m["confident_incorrect_count"] == 2
    assert m["confident_incorrect_rate"] == 0.5
    assert m["unreadable_accepted_rate"] == 0.5


def test_bootstrap_identical_is_zero():
    rows = [_row(str(i), correct=bool(i % 2), sess=f"s{i % 5}") for i in range(50)]
    b = paired_cluster_bootstrap(rows, rows)
    assert b.delta == 0 and b.lo == 0 and b.hi == 0


def test_bootstrap_detects_improvement():
    a = [_row(str(i), correct=False, sess=f"s{i % 10}") for i in range(100)]
    b = [_row(str(i), correct=True, sess=f"s{i % 10}") for i in range(100)]
    assert paired_cluster_bootstrap(a, b).lo > 0.9


def test_choose_threshold():
    rows = [_row(str(i), conf=i / 100, correct=i >= 50, accepted=True) for i in range(100)]
    thr = choose_threshold(rows, 0.99, min_support=10)
    assert thr is not None and thr >= 0.49
    assert choose_threshold(rows[:5], 0.99, min_support=10) is None


@pytest.mark.parametrize("pred,gt,shape", [
    ("1,284", "1,234", "digit_substitution"), ("1234", "1,234", "separator"),
    ("123", "1234", "truncation"), ("12345", "1234", "insertion"), ("$12", "12", "sign_or_symbol"),
    ("abc", "1234", "other"),
])
def test_error_shapes(pred, gt, shape):
    assert error_shape(pred, gt) == shape


def test_categorize():
    assert categorize(_row("a")) == "correct"
    assert categorize(_row("a", readable=False, accepted=True, correct=False)) == "hallucination"
    assert categorize(_row("a", accepted=False, correct=False, raw_correct=True)) == "correct_rejected"
    assert categorize(_row("a", accepted=False, correct=False, status="not_detected")) == "missing"


def test_platt_fit_converges_when_full_newton_step_overshoots():
    """Phase 2: PP-OCRv5 train scores (mostly > 0.9, 56% correct) made the undamped Newton fit
    diverge (a = 2.2e6). Scores concentrated near 1 with a weak score/correctness link reproduce it."""
    rng = np.random.default_rng(0)
    raw = np.clip(1 - rng.gamma(0.6, 0.04, 900), 0.05, 0.9999)
    correct = (rng.random(900) < 0.3 + 0.5 * raw).astype(float)
    cal = PlattCalibrator.fit(raw, correct)
    assert 0 < cal.a < 50 and abs(cal.b) < 50
    probs = cal.transform_many(raw)
    assert np.all((probs > 0) & (probs < 1))
    # same answer as before on well-conditioned data (the line search accepts full Newton steps)
    raw2 = rng.uniform(0.05, 0.95, 800)
    y2 = (rng.random(800) < raw2 ** 2).astype(float)
    c2 = PlattCalibrator.fit(raw2, y2)
    assert 1.0 < c2.a < 3.0
