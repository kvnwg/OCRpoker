"""Capture-statistics calibration (visrec.physical.calibrate). All inputs are SYNTHETIC: statistics of
known simulator parameters, or hand-made rows with a known answer."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from visrec.physical import calibrate as C

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs" / "synth" / "default.yaml"
BASE = yaml.safe_load(DEFAULT.read_text())["camera"]
EFFECTS0 = {"moire_peak": 0.0, "glare_max": 0.0, "motion_px": 0.0, "defocus_px": 0.0}


def _broad(n=80, seed=0, roll_sign=1.0, k1_tracks=True):
    """Rows like synth_samples(): measured statistics + the simulator's true parameters."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        t = {"screen_frac": rng.uniform(0.5, 0.92), "yaw_deg": rng.uniform(-35, 35), "pitch_deg": rng.uniform(-25, 25),
             "roll_deg": rng.uniform(-8, 8), "jpeg_quality": float(rng.integers(40, 95)),
             "lens_k1": rng.uniform(-0.12, 0.12), **EFFECTS0}
        rows.append({"screen_frac": t["screen_frac"] + rng.normal(0, 0.003), "yaw_deg": t["yaw_deg"] + rng.normal(0, 0.3),
                     "pitch_deg": t["pitch_deg"] + rng.normal(0, 0.3),
                     "roll_deg": roll_sign * (t["roll_deg"] + rng.normal(0, 0.1)), "jpeg_quality": t["jpeg_quality"],
                     "lens_k1": t["lens_k1"] + rng.normal(0, 0.002) if k1_tracks else rng.uniform(-0.1, 0.1),
                     "true": t})
    return rows


def _real(n=20, seed=1, roll_sign=1.0, k1_bias=0.0):
    """A handheld session that always tilts the same way: true roll -4 +- 0.5 deg, JPEG 92, k1 = 0."""
    rng = np.random.default_rng(seed)
    return [{"screen_frac": 0.6 + rng.normal(0, 0.01), "yaw_deg": rng.normal(0, 1.5), "pitch_deg": rng.normal(0, 1.5),
             "roll_deg": roll_sign * rng.normal(-4, 0.5), "jpeg_quality": 92.0,
             "lens_k1": k1_bias + rng.normal(0, 0.0005)} for _ in range(n)]


def test_direct_ranges_are_real_percentiles_and_keep_the_sign():
    real = _real()
    cam, notes = C.propose_direct(real, _broad(), BASE)
    lo, hi = cam["roll"]
    assert -5.5 < lo < hi < -2.5, cam["roll"]                   # one-sided: the owner tilts one way
    assert cam["jpeg_quality"] == [92, 93]                      # generator floors: [92, 93) -> 92
    assert cam["screen_frac"][0] < 0.6 < cam["screen_frac"][1] and cam["screen_frac"][1] - cam["screen_frac"][0] < 0.06
    assert notes["roll"]["spearman"] > 0.8 and notes["roll"]["decision"].startswith("measured directly")
    assert BASE["roll"] == [-8, 8]                              # the base dict is not modified


def test_direct_sign_convention_is_taken_from_the_simulator_batch():
    """If the measurement's angle convention is the opposite of the generator's, the batch shows a
    negative correlation and the real values are flipped into the generator's convention."""
    cam, notes = C.propose_direct(_real(roll_sign=-1.0), _broad(roll_sign=-1.0), BASE)
    assert notes["roll"]["spearman"] < -0.8
    lo, hi = cam["roll"]
    assert -5.5 < lo < hi < -2.5, cam["roll"]


def test_direct_parameter_that_the_measurement_does_not_track_keeps_its_base_range():
    cam, notes = C.propose_direct(_real(), _broad(k1_tracks=False), BASE)
    assert cam["lens_k1"] == BASE["lens_k1"] and "does not track" in notes["lens_k1"]["decision"]
    cam, notes = C.propose_direct(_real(), _broad(), BASE, skip={"roll"})
    assert cam["roll"] == BASE["roll"] and "reverted" in notes["roll"]["decision"]


def test_measurement_bias_is_removed_using_the_fit_batch():
    """lens k1 = 0 measured as +0.005 (a measurement bias): the fit batch, simulated with the proposed
    range, shows median(measured - true) = +0.005, and the range is shifted back over the truth."""
    real = _real(k1_bias=0.005)
    cam, notes = C.propose_direct(real, _broad(), BASE)
    assert cam["lens_k1"][0] > 0.003                            # biased before correction
    rng = np.random.default_rng(5)
    fit = []
    for _ in range(60):
        k = rng.uniform(*cam["lens_k1"])
        fit.append({"lens_k1": k + 0.005 + rng.normal(0, 0.0005), "true": {"lens_k1": k, **EFFECTS0}})
    C.debias_direct(cam, notes, fit)
    lo, hi = cam["lens_k1"]
    assert lo < 0.0 < hi and hi - lo < 0.004, cam["lens_k1"]
    assert abs(notes["lens_k1"]["measurement_bias"] - 0.005) < 0.0005 and "shifted" in notes["lens_k1"]["decision"]
    # an unbiased measurement is left alone
    cam2, notes2 = C.propose_direct(_real(), _broad(), BASE)
    before = list(cam2["screen_frac"])
    fit2 = [{"screen_frac": s + rng.normal(0, 0.003), "true": {"screen_frac": s, **EFFECTS0}}
            for s in rng.uniform(*before, size=60)]
    C.debias_direct(cam2, notes2, fit2)
    assert cam2["screen_frac"] == before


def _effect_rows(n, p_on, fp_rate, rng):
    """moire_peak statistic: absent -> ~15 (a fraction fp_rate of false alarms in 120-200), present -> 120-465."""
    rows = []
    for _ in range(n):
        on = rng.random() < p_on
        strength = rng.uniform(0.2, 0.9) if on else 0.0
        stat = 15 + 500 * strength if on else (rng.uniform(120, 200) if rng.random() < fp_rate else rng.normal(15, 2))
        rows.append({"moire_peak": stat, "true": {**EFFECTS0, "moire_peak": strength}})
    return rows


def test_effect_prevalence_is_corrected_for_false_alarms():
    """No real capture has moire, but 10% look like it (false alarms at the same rate as in the simulator
    batch): the raw fraction above the threshold (~0.1) is corrected to ~0 (Rogan-Gladen)."""
    rng = np.random.default_rng(0)
    fit = _effect_rows(400, 0.5, 0.1, rng)
    real = [{"moire_peak": r["moire_peak"]} for r in _effect_rows(200, 0.0, 0.1, rng)]
    cam, notes = C.propose(real, fit, json.loads(json.dumps(BASE)))
    n = notes["moire"]
    assert n["balanced_accuracy"] >= C.BALANCED and 0.05 < n["fraction_above_threshold"] < 0.2
    assert cam["moire"]["p"] <= 0.05, n
    # and a real session where half the captures show moire is estimated near 0.5
    real2 = [{"moire_peak": r["moire_peak"]} for r in _effect_rows(200, 0.5, 0.1, rng)]
    cam2, _ = C.propose(real2, fit, json.loads(json.dumps(BASE)))
    assert 0.35 < cam2["moire"]["p"] < 0.65


def test_calibrate_never_writes_the_base_config(tmp_path):
    digest = hashlib.sha256(DEFAULT.read_bytes()).hexdigest()
    for target in (DEFAULT, tmp_path / "default.yaml"):
        with pytest.raises(ValueError, match="default.yaml"):
            C.calibrate(tmp_path / "no_dataset", target, tmp_path / "rep")
    assert hashlib.sha256(DEFAULT.read_bytes()).hexdigest() == digest


def test_calibrate_refuses_data_not_split_under_the_current_seal(tmp_path):
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "manifest.jsonl").write_text("")
    (ds / "ingest_report.json").write_text(json.dumps({"uid": "x", "deck": {"dir": str(tmp_path)}}))
    (ds / "splits.json").write_text(json.dumps({"holdout": {"seal_sha256": "0" * 64}, "splits": {}}))
    with pytest.raises(RuntimeError, match="seal"):
        C.calibrate(ds, tmp_path / "calibrated_from_x.yaml", tmp_path / "rep")
    assert not (tmp_path / "calibrated_from_x.yaml").exists()


def test_measurements_recover_known_simulator_parameters(tmp_path):
    """The statistics measured on simulator captures of the marker deck track the known parameters."""
    cam = json.loads(json.dumps(BASE))
    cam.update({"out_sizes": [[1600, 1200]], "screen_frac": [0.6, 0.7], "yaw": [-12, 12], "pitch": [-8, 8],
                "roll": [-4, 4], "lens_k1": [0.0, 0.0], "jpeg_quality": [83, 84], "noise_sigma": [1.0, 1.01],
                "moire": {"p": 0.0, "strength": [0.2, 0.9]}, "glare": {**BASE["glare"], "p": 0.0},
                "motion": {"p": 0.0, "length": [1, 10]}, "defocus": {"p": 0.0, "radius": [0.5, 2.5]},
                "occlusion": {"p": 0.0}})
    deck = C._cal_deck(tmp_path, 2)
    rows = C.synth_samples(cam, 4, 7, deck)
    assert len(rows) >= 3
    for r in rows:
        t = r["true"]
        assert r["jpeg_quality"] == 83                               # exact, from the quantisation tables
        assert abs(r["screen_frac"] - t["screen_frac"]) < 0.03
        for k in ("yaw_deg", "pitch_deg", "roll_deg"):               # signed, same convention
            assert abs(r[k] - t[k]) < 1.5, (k, r[k], t[k])
        assert r["text_px"] > 3 and r["defocus_px"] < 1.5 and r["moire_peak"] is not None
        assert r["lens_k1"] is None or abs(r["lens_k1"]) < 0.02
    assert set(C.STAT_KEYS) <= set(rows[0])


def test_a_calibrated_camera_block_is_usable_by_the_generator(tmp_path):
    from visrec.data.synth.generate import generate
    cfg = yaml.safe_load(DEFAULT.read_text())
    cam, _ = C.propose_direct(_real(), _broad(), cfg["camera"])
    cam["out_sizes"] = [[1600, 1200]]
    cfg.update({"camera": cam, "n_families": 1, "sessions_per_family": 1, "frames_per_session": 2, "write_clean": False})
    out = generate(cfg, tmp_path / "gen")
    assert out["samples"] == 2
    params = [json.loads(line)["capture"]["params"] for line in (tmp_path / "gen" / "manifest.jsonl").read_text().splitlines()]
    assert all(p["jpeg_quality"] == 92 and -6.5 < p["roll"] < -1.5 for p in params), params
