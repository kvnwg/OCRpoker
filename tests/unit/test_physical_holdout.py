from pathlib import Path

import pytest
import yaml

from visrec.data.manifest import Sample
from visrec.data.split import assign_splits, check_leakage
from visrec.physical.deck import KitConfig
from visrec.physical.holdout import (SEALED_SHA256, SealError, canonical_sha256, derive_test_families,
                                     load_holdout, physical_split_config)


def test_seal_verifies_and_is_pinned():
    h = load_holdout()
    assert h.seal_sha256 == SEALED_SHA256
    d = yaml.safe_load(Path(h.path).read_text())
    assert canonical_sha256(d) == d["seal_sha256"] == SEALED_SHA256
    assert h.test_sessions == ("S3",) and len(h.test_ood_families) == 6
    assert set(h.test_ood_families) <= set(h.families)


def test_family_draw_is_reproducible_and_matches_kit():
    h = load_holdout()
    d = yaml.safe_load(Path(h.path).read_text())
    assert derive_test_families(list(h.families), d["draw"]["seed"], d["draw"]["fraction"]) == list(h.test_ood_families)
    kit = KitConfig.load()
    assert kit.family_ids == list(h.families) and kit.kit_id == h.kit_id
    assert set(kit.sessions) == set(h.test_sessions) | set(h.dev_sessions)


def test_tampering_is_detected(tmp_path):
    h = load_holdout()
    d = yaml.safe_load(Path(h.path).read_text())
    d["test_sessions"] = ["S1"]          # e.g. "move" the held-out session after seeing results
    p = tmp_path / "holdout.yaml"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(SealError):
        load_holdout(p)
    d["seal_sha256"] = canonical_sha256(d)  # even with a recomputed seal, the pinned constant disagrees
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(SealError):
        load_holdout(p)


def test_physical_split_routes_sealed_data():
    h = load_holdout()
    dev_fam = h.dev_families[0]
    ood_fam = h.test_ood_families[0]
    samples = []
    for sess in ("S1", "S3"):
        for fam in (dev_fam, ood_fam, h.dev_families[1]):
            for k in range(3):
                samples.append(Sample(f"{sess}-{fam}-{k}", "l", f"u{sess}__{fam}", fam, "camera", {"a": "1"},
                                      image="x.jpg", capture={"capture_session": sess}))
    cfg = physical_split_config(samples, h)
    splits = assign_splits(samples, cfg)
    assert check_leakage(samples, splits) == []
    by = {s.sample_id: s for s in samples}
    assert {by[i].capture["capture_session"] for i in splits["test_id"]} == {"S3"}
    assert all(by[i].interface_family != ood_fam for i in splits["test_id"])
    assert {by[i].interface_family for i in splits["test_ood"]} == {ood_fam}
    dev = splits["train"] + splits["val"]
    assert all(by[i].capture["capture_session"] == "S1" and by[i].interface_family != ood_fam for i in dev)
    bad = [Sample("x", "l", "s", dev_fam, "camera", {}, image="x.jpg", capture={"capture_session": "S9"})]
    with pytest.raises(ValueError):
        physical_split_config(bad, h)
