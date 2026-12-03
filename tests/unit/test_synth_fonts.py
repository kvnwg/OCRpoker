"""Portable synthetic data: `font_dirs` restricts font search to vendored fonts (assets/fonts)."""
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from visrec.data.synth.render import FONT_CANDIDATES, find_fonts

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "fonts"


def test_vendored_fonts_present_licensed_and_small():
    ttfs = sorted(ASSETS.glob("*.ttf"))
    assert len(ttfs) >= 3
    assert all(p.name in FONT_CANDIDATES for p in ttfs)
    assert sum(p.stat().st_size for p in ASSETS.iterdir()) < 5_000_000
    for lic in ("LICENSE-DejaVu.txt", "LICENSE-Liberation.txt", "LICENSE-JetBrainsMono.txt"):
        assert (ASSETS / lic).stat().st_size > 1000


def test_font_dirs_searches_only_given_dirs(tmp_path):
    fonts = find_fonts(font_dirs=["assets/fonts"])  # relative: resolved against CWD, then repo root
    assert fonts and all(p.parent == ASSETS for p in fonts.values())
    assert set(fonts) == {p.name for p in ASSETS.glob("*.ttf")}
    assert list(fonts) == [c for c in FONT_CANDIDATES if c in fonts]  # deterministic order
    assert find_fonts(font_dirs=[str(tmp_path)]) == {}  # empty dir: no fallback to system fonts


def test_font_dirs_missing_dir_is_an_error():
    with pytest.raises(FileNotFoundError):
        find_fonts(font_dirs=["no/such/font/dir"])


def test_v2_portable_config_is_default_plus_fonts_seed_and_size():
    d = yaml.safe_load((ROOT / "configs/synth/default.yaml").read_text())
    v2 = yaml.safe_load((ROOT / "configs/synth/v2_portable.yaml").read_text())
    assert v2.pop("font_dirs") == ["assets/fonts"]
    assert v2.pop("seed") != d.pop("seed")
    assert (v2.pop("n_families"), v2.pop("sessions_per_family"), v2.pop("frames_per_session")) == (12, 8, 8)
    for k in ("n_families", "sessions_per_family", "frames_per_session"):
        d.pop(k)
    assert v2 == d
    assert "font_dirs" not in yaml.safe_load((ROOT / "configs/synth/default.yaml").read_text())


def test_portable_generation_is_deterministic(tmp_path):
    from visrec.data.synth.generate import generate
    cfg = yaml.safe_load((ROOT / "configs/synth/v2_portable.yaml").read_text())
    cfg.update(n_families=1, sessions_per_family=1, frames_per_session=2, write_clean=False)
    a, b = tmp_path / "a", tmp_path / "b"
    generate(cfg, a); generate(cfg, b)
    for rel in ["manifest.jsonl", "families.json", *[p.relative_to(a).as_posix() for p in (a / "images").rglob("*.jpg")]]:
        assert hashlib.sha256((a / rel).read_bytes()).digest() == hashlib.sha256((b / rel).read_bytes()).digest(), rel
    fam = json.loads((a / "families.json").read_text())[0]
    assert {fam["caption_font"], fam["value_font"]} <= {p.name for p in ASSETS.glob("*.ttf")}
