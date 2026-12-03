import shutil

import cv2
import numpy as np
import pytest

from tests.conftest import needs_ppocrv5
from visrec.engines.base import EngineUnavailable
from visrec.engines.ppocrv5 import MODELS, model_path


def _line(text="Total 1,234.56", h=60, w=400):
    img = np.full((h, w, 3), 255, np.uint8)
    cv2.putText(img, text, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 2)
    return img


def test_registry_is_pinned():
    for spec in MODELS.values():
        assert len(spec["revision"]) == 40
        assert set(spec["files"]) == {"inference.onnx", "inference.yml"}
        assert all(len(h) == 64 for h in spec["files"].values())


def test_missing_models_unavailable(tmp_path):
    pytest.importorskip("onnxruntime")
    from visrec.engines.ppocrv5 import PPOCRv5Engine
    with pytest.raises(EngineUnavailable):
        PPOCRv5Engine(models_dir=str(tmp_path))


@needs_ppocrv5
def test_hash_mismatch_refused(tmp_path):
    from visrec.engines.ppocrv5 import PPOCRv5Engine
    for f in MODELS["PP-OCRv5_mobile_rec"]["files"]:
        dst = model_path("PP-OCRv5_mobile_rec", f, tmp_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(model_path("PP-OCRv5_mobile_rec", f), dst)
    PPOCRv5Engine(models_dir=str(tmp_path), line_mode="rec_only")  # intact copy loads
    with open(model_path("PP-OCRv5_mobile_rec", "inference.yml", tmp_path), "a") as fh:
        fh.write("#tampered\n")
    with pytest.raises(EngineUnavailable, match="SHA-256"):
        PPOCRv5Engine(models_dir=str(tmp_path), line_mode="rec_only")


@needs_ppocrv5
@pytest.mark.parametrize("line_mode", ["det_rec", "rec_only"])
def test_reads_line_confidence_in_unit_interval(line_mode):
    from visrec.engines import create_engine
    eng = create_engine("ppocrv5", line_mode=line_mode)
    for img in (_line(), cv2.cvtColor(_line(), cv2.COLOR_BGR2GRAY)):
        cands = eng.recognize_line(img)
        assert cands and "234.56" in cands[0].text
        assert 0.0 <= cands[0].confidence <= 1.0
    if line_mode == "det_rec":  # rec_only has no "is there text" stage: on a blank crop it emits '['
        assert eng.recognize_line(np.full((40, 300, 3), 255, np.uint8)) == []
    assert eng.recognize_line(np.zeros((0, 5, 3), np.uint8)) == []
    assert line_mode in eng.version() and "PP-OCRv5_mobile_rec" in eng.version()


@needs_ppocrv5
def test_charset_filtering_lowers_confidence():
    from visrec.engines import create_engine
    eng = create_engine("ppocrv5", enforce_charset=True)
    free = eng.recognize_line(_line())[0]
    digits = eng.recognize_line(_line(), charset="0123456789.,")[0]
    assert set(digits.text) <= set("0123456789., ")
    assert digits.confidence < free.confidence


@needs_ppocrv5
def test_detect_text_quads():
    from visrec.engines import create_engine
    eng = create_engine("ppocrv5")
    assert eng.supports_detection
    canvas = np.full((400, 700, 3), 255, np.uint8)
    canvas[100:160, 50:450] = _line()
    canvas[250:310, 200:600] = _line()
    quads = eng.detect_text(canvas)
    assert len(quads) == 2 and all(q.shape == (4, 2) for q in quads)
    assert quads[0][:, 1].max() < 200 < quads[1][:, 1].min()  # sorted top-to-bottom
