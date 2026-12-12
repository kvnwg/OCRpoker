import json

import numpy as np
import pytest

from tests.conftest import needs_ppocrv5, needs_rapidocr, needs_tesseract
from visrec.checkpoint import save_checkpoint, verify_checkpoint
from visrec.data.synth.render import find_fonts, make_family, render
from visrec.engines import create_engine
from visrec.pipeline import PipelineConfig, RecognitionPipeline
from visrec.types import FieldStatus


def _clean_screen(seed=0):
    fam = make_family("famE", np.random.default_rng(seed), find_fonts(), font_px_range=(28, 36), theme="light")
    return fam, render(fam, np.random.default_rng(seed + 1))


@pytest.mark.engine
@pytest.mark.parametrize("engine", [pytest.param("tesseract", marks=needs_tesseract),
                                    pytest.param("rapidocr", marks=needs_rapidocr),
                                    pytest.param("ppocrv5", marks=needs_ppocrv5)])
def test_pipeline_reads_clean_render(engine):
    fam, scr = _clean_screen()
    cfg = PipelineConfig(name="t", screen_mode="rectified", engine={"name": engine}, min_confidence=0.0)
    rec = RecognitionPipeline(cfg).process(scr.image, fam.layout(), "x")
    correct = sum(f.status == FieldStatus.ACCEPTED and f.value == scr.values[n] for n, f in rec.fields.items())
    # clean, large, dark-on-light text: an engine that cannot read most of it is broken/misconfigured
    assert correct >= 0.7 * len(rec.fields), {n: (f.status, f.raw_text, scr.values[n]) for n, f in rec.fields.items()}


def test_no_screen_yields_no_values(layout):
    class Dummy:
        name = "dummy"
        def recognize_line(self, crop, charset=""):
            raise AssertionError("must not be called without a screen")
        def version(self):
            return "dummy"
    cfg = PipelineConfig(name="t", screen_mode="detect")
    rec = RecognitionPipeline(cfg, engine=Dummy()).process(np.full((300, 400, 3), 128, np.uint8), layout)
    assert all(f.status == FieldStatus.NO_SCREEN and f.value is None for f in rec.fields.values())


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        PipelineConfig.from_dict({"name": "x", "bogus": 1})


def test_config_fingerprint_changes():
    a = PipelineConfig(name="a"); b = a.with_overrides(field_ops=["to_gray"])
    assert a.fingerprint() != b.fingerprint()


def test_checkpoint_immutable_and_verified(tmp_path):
    src = tmp_path / "c.json"; src.write_text(json.dumps({"kind": "identity"}))
    art = save_checkpoint(src, tmp_path / "ck", {"note": "t"})
    assert verify_checkpoint(tmp_path / "ck") == art
    with pytest.raises(FileExistsError):
        save_checkpoint(src, tmp_path / "ck", {})
    art.write_text("tampered")
    with pytest.raises(ValueError):
        verify_checkpoint(tmp_path / "ck")


@needs_tesseract
def test_tesseract_engine_error_means_not_detected(monkeypatch):
    """A tesseract abort on one crop (Phase 2: SIGFPE, rc -8) yields no candidates, not a crashed run."""
    eng = create_engine("tesseract")

    def boom(*a, **k):
        raise eng._pt.TesseractError(-8, "")

    monkeypatch.setattr(eng._pt, "image_to_data", boom)
    assert eng.recognize_line(np.full((20, 60, 3), 255, np.uint8), "0123456789") == []
    assert eng.n_engine_errors == 1
