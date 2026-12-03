"""Simulated end-to-end test of the physical-camera track (SYNTHETIC; physical validation is pending).

The camera simulator "photographs" and "films" the offline slideshow deck; the owner-facing harness
``scripts/device_session.sh`` then ingests, validates, splits under the sealed hold-out, evaluates and
writes the summary. Everything the harness recovers from the markers alone is checked against the
simulator's own ground truth (``_truth/``), which the harness never reads.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import HAS_RAPID, HAS_TESS
from visrec.data.manifest import Dataset, camera_provenance_errors, validate_dataset
from visrec.physical.deck import KitConfig, build_deck, load_deck
from visrec.physical.holdout import load_holdout
from visrec.physical.markers import project
from visrec.physical.simulate import simulate_session

ROOT = Path(__file__).resolve().parents[2]
CONFIG = (ROOT / "configs/pipelines/baseline_rapidocr.yaml" if HAS_RAPID else
          ROOT / "configs/pipelines/baseline_tesseract.yaml" if HAS_TESS else None)
DISPLAY = (1280, 720)
pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("physical")
    h = load_holdout()
    fams = [h.dev_families[1], h.dev_families[2], h.test_ood_families[0]]
    kit = KitConfig.load()
    plan = {"S1": (["baseline", "mid_handheld"], None), "S2": (["v_steady"], 1.0), "S3": (["baseline", "v_steady"], 1.0)}
    truth = {}
    for sess, (blocks, interval) in plan.items():
        build_deck(kit, sess, DISPLAY, root / "kit" / sess, families_subset=fams,
                   overrides={"blocks": blocks, "slides_per_family": 1}, interval_s=interval)
        truth[sess] = simulate_session(root / "kit" / sess, root / f"session_{sess}", seed=3,
                                       photo_size=(1280, 960), video_size=(800, 450), screenshots=2 if sess == "S1" else 0,
                                       extra_shots=(sess == "S1"))
    return root, fams, h, truth


def harness(world, sess, *extra):
    root = world[0]
    env = dict(os.environ, VISREC_PYTHON=sys.executable)
    cmd = ["bash", str(ROOT / "scripts/device_session.sh"), str(root / f"session_{sess}"),
           "--data-root", str(root / "data"), "--report-root", str(root / "reports"), "--runs", str(root / "runs")]
    if CONFIG is not None:
        cmd += ["--configs", str(CONFIG)]
    r = subprocess.run(cmd + list(extra), env=env, capture_output=True, text=True, timeout=900, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    uid = next(p.name for p in (root / "data").iterdir() if f"-{sess}-" in p.name and not p.name.endswith("-screen"))
    return root / "data" / uid, root / "reports" / uid


def _quad_errors(ds, deck, truth):
    by_file = {p["file"]: p for p in truth["photos"]}
    by_frame = {(v["file"], f["i"]): f for v in truth["videos"] for f in v["frames"]}
    errs = []
    for s in ds.samples:
        t = by_file[Path(s.image).name] if s.image else by_frame[(Path(s.video).name, s.frame_index)]
        assert t["code"] == s.capture["slide"]["code"], s.sample_id          # slide identity from markers
        assert not t.get("torn"), f"{s.sample_id} is a torn frame"
        if s.screen_quad is None:
            continue
        kind = "_twin_geom" if s.capture["slide"]["kind"] == "twin" else "_geom"
        true_q = project(np.array(t["H"]), deck[kind][s.interface_family].content_corners())
        errs.append(float(np.linalg.norm(np.array(s.screen_quad) - true_q, axis=1).max()))
    return errs


def test_stills_session_end_to_end(world):
    root, fams, h, truth = world
    ds_dir, rep = harness(world, "S1", "--replay", "off")
    ds = Dataset(ds_dir)
    deck = load_deck(root / "kit" / "S1")
    ingest = json.loads((ds_dir / "ingest_report.json").read_text())
    n_marker = sum(p["kind"] == "marker" for p in truth["S1"]["photos"])
    n_twin = sum(p["kind"] == "twin" for p in truth["S1"]["photos"])
    assert ingest["by_kind"] == {"marker": n_marker, "twin": n_twin}, ingest["by_kind"]
    assert ingest["photos"]["status"].get("card_ignored") == 1 and ingest["rejects"] == 1   # title card / no screen
    errs = _quad_errors(ds, deck, truth["S1"])
    assert len(errs) == n_marker + n_twin and max(errs) < 2.0, errs
    # never labelled camera; provenance complete as it would be for camera data
    assert {s.source for s in ds.samples} == {"synthetic"}
    assert all(camera_provenance_errors(s.capture) == [] for s in ds.samples)
    assert validate_dataset(ds_dir).ok
    splits = json.loads((ds_dir / "splits.json").read_text())
    assert splits["holdout"]["seal_sha256"] == h.seal_sha256 and not splits["splits"]["test_id"]
    by = {s.sample_id: s for s in ds.samples}
    assert {by[i].interface_family for i in splits["splits"]["test_ood"]} == {h.test_ood_families[0]}
    s = json.loads((rep / "summary.json").read_text())
    assert s["simulated"] and s["label"].startswith("SYNTHETIC") and "SYNTHETIC" in (rep / "summary.md").read_text()
    assert s["sealed_not_evaluated"]["test_ood"] == len(splits["splits"]["test_ood"])
    if CONFIG is None:
        pytest.skip("no OCR engine installed: ingest/validate/split checked only")
    dev = next(iter(s["configs"].values()))["sets"]["dev"]
    assert set(dev) == {"oracle", "detect", "detect_masked", "twin_detect", "twin_oracle", "clean"}
    for mode, b in dev.items():
        for k in ("field_accuracy", "record_accuracy", "mean_cer", "confident_incorrect_rate", "missing_rate"):
            assert b[k] is not None, (mode, k)
        assert b["calibration"]["ece"] is not None and b["latency_ms"]["end_to_end"]["p99"] is not None
        assert b["resources"]["peak_rss_mb_incl_children"] and Path(b["run"]).is_dir()
        assert b["ci"]["field_accuracy_by_display"]["ci_lo"] <= b["field_accuracy"] <= b["ci"]["field_accuracy_by_display"]["ci_hi"]
    for mode in ("detect", "detect_masked", "twin_detect"):
        assert dev[mode]["detection_counts"]["n"] == dev[mode]["samples"]
    # clean digital baseline from the (simulated) screenshots: separate dataset and summary
    scr = json.loads((root / "reports" / f"{s['uid']}-screen" / "summary.json").read_text())
    assert scr["ingest"]["samples"] == 2 and scr["kind"] == "screen"


def test_video_session_alignment_and_realtime_replay(world):
    root, fams, h, truth = world
    ds_dir, rep = harness(world, "S2", "--replay", "wall", "--modes", "oracle,detect")
    ds = Dataset(ds_dir)
    ingest = json.loads((ds_dir / "ingest_report.json").read_text())
    blk = ingest["videos"]["v_steady.mp4"]["blocks"]["v_steady"]
    assert blk["alignment"]["agreement"] >= 0.95 and blk["selected"] > 0
    errs = _quad_errors(ds, load_deck(root / "kit" / "S2"), truth["S2"])
    assert errs and max(errs) < 2.0
    torn = sum(f["torn"] for v in truth["S2"]["videos"] for f in v["frames"])
    assert torn > 0, "the simulator should produce rolling-shutter tears at slide changes"
    if CONFIG is None:
        pytest.skip("no OCR engine installed")
    s = json.loads((rep / "summary.json").read_text())
    r = s["replay"]["v_steady.mp4"]
    n_frames = len(truth["S2"]["videos"][0]["frames"])
    assert r["clock"] == "wall" and r["frames_total"] == n_frames and r["frames_processed"] > 0
    # frames showing a sealed (held-out family) slide are skipped, never recognised or scored
    assert r["frames_processed"] + r["frames_dropped"] + r["frames_sealed_skipped"] == n_frames
    assert r["frames_sealed_skipped"] > 0 and r["drop_policy"] == "skip_to_latest"
    assert r["camera_connection_stability"].startswith("not_applicable") and r["windows"]
    assert r["scored_frames"] > 0 and r["field_accuracy_processed"] is not None
    assert {"latency_ms_slope_per_10min", "rss_mb_slope_per_10min", "error_rate_by_window",
            "exceptions_total"} <= set(r["stability"])


def test_heldout_session_is_sealed(world):
    root, fams, h, truth = world
    ds_dir, rep = harness(world, "S3", "--replay", "wall", "--modes", "oracle")
    splits = json.loads((ds_dir / "splits.json").read_text())["splits"]
    assert splits["test_id"] and splits["test_ood"] and not splits["train"] and not splits["val"]
    s = json.loads((rep / "summary.json").read_text())
    assert s["sealed_not_evaluated"] == {"test_id": len(splits["test_id"]), "test_ood": len(splits["test_ood"])}
    for c in s["configs"].values():
        assert not c.get("sets"), "sealed data must not be evaluated during development"
    assert all(v.get("status", "").startswith("sealed") for v in s["replay"].values())
    # sealed data never calibrates anything either
    r = subprocess.run([sys.executable, "-m", "visrec.cli", "physical", "calibrate", str(ds_dir), "--config-dir",
                        str(root / "cal_S3"), "--report-dir", str(root / "cal_S3"), "--n-synth", "5"],
                       capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert r.returncode != 0 and "development data only" in r.stderr and not (root / "cal_S3").exists()
    if CONFIG is None:
        return
    # the owner's acceptance run (explicit --allow-test) evaluates the sealed sets
    _, rep2 = harness(world, "S3", "--replay", "off", "--modes", "oracle", "--allow-test",
                      "--report-root", str(root / "reports_acceptance"))
    s2 = json.loads(next((root / "reports_acceptance").glob("*S3*/summary.json")).read_text())
    sets = next(iter(s2["configs"].values()))["sets"]
    assert set(sets) == {"test_id", "test_ood"} and s2["allow_test"]


def test_pilot_session_calibrates_synthetic_ranges(world, tmp_path):
    """P0 (pilot, development data only): the harness measures capture statistics and writes
    calibrated_from_<id>.yaml plus the real-vs-synthetic report; default.yaml is never modified."""
    import hashlib
    import yaml
    from visrec.data.synth.generate import generate
    root, fams, h, truth = world
    build_deck(KitConfig.load(), "P0", DISPLAY, root / "kit" / "P0", families_subset=h.dev_families[1:5],
               overrides={"blocks": ["pilot_stills"]})                  # 4 families x 2 photos
    simulate_session(root / "kit" / "P0", root / "session_P0", seed=5, photo_size=(1280, 960))
    default = ROOT / "configs" / "synth" / "default.yaml"
    digest = hashlib.sha256(default.read_bytes()).hexdigest()
    cal = tmp_path / "cal"
    ds_dir, rep = harness(world, "P0", "--replay", "off", "--modes", "oracle", "--calibrated-config-dir", str(cal),
                          "--calibrate-n-synth", "16")
    splits = json.loads((ds_dir / "splits.json").read_text())["splits"]
    assert not splits["test_id"] and not splits["test_ood"], "pilot data is development data only"
    cfg_path = cal / f"calibrated_from_{ds_dir.name}.yaml"
    text = cfg_path.read_text()
    assert "SIMULATED source" in text
    cfg = yaml.safe_load(text)
    assert cfg["calibration"]["simulated_source"] and cfg["calibration"]["n_real_samples"] >= 5
    assert cfg["camera"]["jpeg_quality"] == [92, 93]            # the simulator's JPEG quality, exactly
    lo, hi = cfg["camera"]["screen_frac"]
    assert 0.4 < lo < hi < 0.8                                 # narrower than the guessed [0.5, 0.92]
    report = (rep / "calibration.md").read_text()
    assert "Real vs synthetic distributions" in report and "SIMULATED" in report
    assert hashlib.sha256(default.read_bytes()).hexdigest() == digest
    cfg.update({"n_families": 1, "sessions_per_family": 1, "frames_per_session": 2, "write_clean": False})
    assert generate(cfg, tmp_path / "gen")["samples"] == 2     # the proposed config drives the generator


def test_harness_stops_when_ingest_refuses(world, tmp_path):
    """Simulator photos relabelled as a real session must be refused, and the harness must stop
    (no validation, split or evaluation of anything) with a non-zero exit."""
    import shutil
    import yaml
    root = world[0]
    sess = tmp_path / "fake_camera"
    shutil.copytree(root / "session_S1", sess)
    d = yaml.safe_load((sess / "session.yaml").read_text())
    d["simulated"] = False
    (sess / "session.yaml").write_text(yaml.safe_dump(d))
    shutil.rmtree(sess / "screenshots")
    env = dict(os.environ, VISREC_PYTHON=sys.executable)
    r = subprocess.run(["bash", str(ROOT / "scripts/device_session.sh"), str(sess), "--data-root", str(tmp_path / "d"),
                        "--report-root", str(tmp_path / "r"), "--runs", str(tmp_path / "runs"), "--replay", "off"],
                       env=env, capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 3, r.stdout[-2000:] + r.stderr[-2000:]
    assert "camera simulator" in r.stdout + r.stderr and "ingest FAILED" in r.stdout
    assert not list((tmp_path / "r").glob("*/summary.json")) and not (tmp_path / "runs").exists() or \
        not any((tmp_path / "runs").iterdir())
