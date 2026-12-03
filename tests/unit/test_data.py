import json

import numpy as np
import pytest

from visrec.data.manifest import Dataset, Sample, validate_dataset, write_manifest
from visrec.data.split import SplitConfig, assign_splits, check_leakage, write_splits
from visrec.io.images import save_image
from visrec.layout import save_layout


def _samples(n_fam=6, n_sess=5, n_frames=3):
    out = []
    for f in range(n_fam):
        for s in range(n_sess):
            for k in range(n_frames):
                out.append(Sample(f"f{f}s{s}k{k}", "t", f"f{f}s{s}", f"fam{f}", "synthetic", {"amount": "1.5"},
                                  image=f"i/{f}_{s}_{k}.png"))
    return out


def test_split_deterministic_and_leak_free():
    s = _samples()
    a = assign_splits(s, SplitConfig(seed=3))
    b = assign_splits(list(reversed(s)), SplitConfig(seed=3))
    assert a == b
    assert check_leakage(s, a) == []
    assert a["test_ood"], "some family must be held out"
    by_id = {x.sample_id: x for x in s}
    ood = {by_id[i].interface_family for i in a["test_ood"]}
    for split in ("train", "val", "test_id"):
        assert not ood & {by_id[i].interface_family for i in a[split]}


def test_split_stable_when_data_added():
    s = _samples(n_sess=4)
    a = assign_splits(s, SplitConfig(seed=3, ood_families=["fam0"]))
    more = s + [Sample("new", "t", "f1s99", "fam1", "synthetic", {}, image="x.png")]
    b = assign_splits(more, SplitConfig(seed=3, ood_families=["fam0"]))
    for k in a:
        assert set(a[k]) <= set(b[k])


def test_explicit_ood_families():
    s = _samples()
    a = assign_splits(s, SplitConfig(ood_families=["fam2"]))
    assert all(i.startswith("f2") for i in a["test_ood"])


def test_leakage_detected():
    s = _samples()
    a = assign_splits(s, SplitConfig(seed=1))
    sess_sample = a["train"][0]
    sess = sess_sample[: sess_sample.index("k")]
    victim = next(i for i in a["train"] if i.startswith(sess) and i != sess_sample)
    a["train"].remove(victim); a["val"].append(victim)
    assert any("session" in p for p in check_leakage(s, a))


def _make_ds(tmp_path, layout, samples, imgs=True):
    save_layout(layout, tmp_path / "layouts" / "t.yaml")
    if imgs:
        for i, s in enumerate(samples):
            save_image(tmp_path / s.image, np.full((20, 20, 3), i, np.uint8))
    write_manifest(samples, tmp_path / "manifest.jsonl")
    return tmp_path


CAMERA_CAPTURE = {"device_model": "phone", "capture_session": "S1", "capture_date": "2026-12-10",
                  "distance_bucket": "mid", "angle_bucket": "frontal", "lighting": "room_on",
                  "monitor_model": "monitor", "content_owner": "project", "authorization": "self"}


def test_validate_ok_and_errors(tmp_path, layout):
    good = [Sample(f"s{i}", "t", f"sess{i}", "famA", "camera", {"amount": "1.25", "label": None},
                   image=f"img/{i}.png", capture=dict(CAMERA_CAPTURE)) for i in range(3)]
    root = _make_ds(tmp_path, layout, good)
    rep = validate_dataset(root)
    assert rep.ok, rep.errors
    assert rep.stats["unreadable_fields"] == 3

    bad = good + [Sample("s0", "t", "sess0", "famB", "camera", {"nope": "1"}, image="img/missing.png")]
    write_manifest(bad, root / "manifest.jsonl")
    errs = " ".join(validate_dataset(root).errors)
    assert "duplicate sample_id" in errs and "missing media" in errs


def test_validate_duplicate_content_and_family_conflict(tmp_path, layout):
    s = [Sample("a", "t", "sess", "famA", "camera", {"amount": "1"}, image="img/a.png"),
         Sample("b", "t", "sess", "famB", "camera", {"amount": "1"}, image="img/b.png")]
    root = _make_ds(tmp_path, layout, s, imgs=False)
    for x in s:
        save_image(root / x.image, np.zeros((10, 10, 3), np.uint8))
    errs = " ".join(validate_dataset(root).errors)
    assert "identical image content" in errs and "spans families" in errs


def test_unknown_manifest_key_rejected(tmp_path):
    (tmp_path / "manifest.jsonl").write_text(json.dumps({
        "sample_id": "a", "layout_id": "t", "session_id": "s", "interface_family": "f", "source": "camera",
        "labels": {}, "image": "x.png", "bogus": 1}) + "\n")
    with pytest.raises(ValueError):
        Dataset(tmp_path)


def test_write_splits_records_hash(tmp_path, layout):
    s = _samples(n_fam=3, n_sess=3, n_frames=1)
    root = _make_ds(tmp_path, layout, s)
    out = write_splits(Dataset(root), SplitConfig(seed=5))
    assert len(out["manifest_sha256"]) == 64
    assert sum(v["samples"] for v in out["summary"].values()) == len(s)


def test_validate_enforces_camera_provenance(tmp_path, layout):
    bare = Sample("c0", "t", "sess0", "famA", "camera", {"amount": "1.25"}, image="img/0.png")
    partial = Sample("c1", "t", "sess1", "famA", "camera", {"amount": "1.25"}, image="img/1.png",
                     capture={**CAMERA_CAPTURE, "lighting": " ", "capture_date": "10/12/2026"})
    shot = Sample("c2", "t", "sess2", "famA", "screenshot", {"amount": "1.25"}, image="img/2.png")
    root = _make_ds(tmp_path, layout, [bare, partial, shot])
    errs = validate_dataset(root).errors
    assert sum("c0: camera provenance" in e for e in errs) == 9
    assert any("c1: camera provenance: capture.lighting missing" in e for e in errs)
    assert any("c1: camera provenance: capture.capture_date '10/12/2026'" in e for e in errs)
    assert not any(e.startswith("c2") for e in errs), "provenance keys are enforced for camera only"


def test_session_overrides_take_precedence_over_hash_not_ood():
    s = _samples(n_fam=4, n_sess=6)
    cfg = SplitConfig(seed=3, ood_families=["fam0"], test_id_fraction=0.0, val_fraction=0.25,
                      session_overrides={"f1s0": "test_id", "f1s1": "test_id", "f0s0": "test_id"})
    a = assign_splits(s, cfg)
    by_id = {x.sample_id: x for x in s}
    assert {by_id[i].session_id for i in a["test_id"]} == {"f1s0", "f1s1"}  # f0s0 is OOD -> test_ood
    assert all(by_id[i].interface_family == "fam0" for i in a["test_ood"])
    assert check_leakage(s, a) == []
    with pytest.raises(ValueError):
        assign_splits(s, SplitConfig(session_overrides={"f1s0": "test_ood"}))
