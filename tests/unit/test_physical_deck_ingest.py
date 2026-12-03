import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from visrec.cli import main
from visrec.data.manifest import Sample
from visrec.physical.deck import KitConfig, build_deck, checklist_markdown, load_deck, session_counts
from visrec.physical.evaluate import mask_markers
from visrec.physical.holdout import load_holdout
from visrec.physical.ingest import Ingestor

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def deck(tmp_path_factory):
    out = tmp_path_factory.mktemp("deck") / "S1"
    h = load_holdout()
    build_deck(KitConfig.load(), "S1", (960, 540), out, families_subset=[h.dev_families[0], h.test_ood_families[0]],
               overrides={"blocks": ["baseline"], "slides_per_family": 1})
    return out


def test_committed_checklists_match_kit_config():
    assert main(["physical", "checklist", "--check", "--out", str(ROOT / "docs/physical/checklists")]) == 0
    kit, h = KitConfig.load(), load_holdout()
    c = session_counts(kit, "S1", h)
    assert c["photos"] == 456 and c["twin_photos"] == 96          # numbers quoted in docs/PHYSICAL_TESTING.md
    assert "HELD-OUT" in checklist_markdown(kit, "S3", h)


def test_deck_is_offline_and_self_consistent(deck):
    html = (deck / "index.html").read_text()
    assert not re.search(r"(?:src|href)\s*=\s*[\"']?(?:https?:)?//", html), "slideshow must not load anything remote"
    assert "http://" not in html and "https://" not in html
    data = json.loads(re.search(r"const D = (\{.*?\});\n", html, re.S).group(1))
    d = load_deck(deck)
    for code, s in data["slides"].items():
        assert (deck / s["src"]).exists()
    kinds = [s["kind"] for s in d["slides"]]
    assert kinds.count("marker") == kinds.count("twin") == 2 and d["seal_sha256"] == load_holdout().seal_sha256
    assert (deck / "session_template.yaml").exists() and (deck / "checklist.md").exists()
    with pytest.raises(FileExistsError):
        build_deck(KitConfig.load(), "S1", (960, 540), deck)    # decks are immutable once built


def _session(tmp_path, deck, **over):
    d = yaml.safe_load((deck / "session_template.yaml").read_text())
    d.update({"deck": str(deck), "capture_date": "2026-12-10", "device_model": "x", "monitor_model": "y"}, **over)
    (tmp_path / "photos").mkdir(exist_ok=True)
    (tmp_path / "session.yaml").write_text(yaml.safe_dump(d))
    return tmp_path


def test_ingest_refuses_heic_and_pre_seal_captures(tmp_path, deck):
    (tmp_path / "a").mkdir()
    s = _session(tmp_path / "a", deck)
    (s / "photos" / "IMG_0001.HEIC").write_bytes(b"\0")
    with pytest.raises(ValueError, match="sips"):
        Ingestor(s, tmp_path / "out_a").run()
    (tmp_path / "b").mkdir()
    s2 = _session(tmp_path / "b", deck, capture_date="2026-11-01")
    with pytest.raises(ValueError, match="precedes the sealed"):
        Ingestor(s2, tmp_path / "out_b")
    (tmp_path / "c").mkdir()
    s3 = _session(tmp_path / "c", deck, session="S2")
    with pytest.raises(ValueError, match="deck is for S1"):
        Ingestor(s3, tmp_path / "out_c")


def test_cropped_marker_mask_paints_ring_not_content():
    img = np.full((400, 600, 3), 30, np.uint8)
    img[50:350, 50:550] = 255                     # white ring area
    img[100:300, 100:500] = (40, 90, 40)          # content
    img[180:220, 200:400] = (230, 230, 230)       # text-like detail in the middle of the content
    s = Sample("x", "l", "s", "f", "synthetic", {}, image="x.jpg",
               capture={"gt": {"ring_quad": [[49.5, 49.5], [549.5, 49.5], [549.5, 349.5], [49.5, 349.5]],
                               "content_edge_quad": [[99.5, 99.5], [499.5, 99.5], [499.5, 299.5], [99.5, 299.5]]}})
    m = mask_markers(img, s)
    assert m[70, 300].max() < 60                  # ring painted with the dark surround
    assert np.array_equal(m[180:220, 200:400], img[180:220, 200:400])   # content detail untouched
    assert abs(int(m[101, 300, 1]) - 90) < 15     # rim just inside the edge repainted with content colour
