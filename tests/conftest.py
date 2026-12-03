import shutil

import numpy as np
import pytest

from visrec.layout import FieldSpec, LayoutSpec


def _has_tesseract() -> bool:
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return shutil.which("tesseract") is not None


def _has_rapidocr() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def _has_ppocrv5() -> bool:
    try:
        import onnxruntime  # noqa: F401
        import pyclipper  # noqa: F401
    except ImportError:
        return False
    from visrec.engines.ppocrv5 import models_present
    return models_present()


HAS_TESS = _has_tesseract()
HAS_RAPID = _has_rapidocr()
HAS_PPOCRV5 = _has_ppocrv5()
needs_tesseract = pytest.mark.skipif(not HAS_TESS, reason="tesseract not installed")
needs_rapidocr = pytest.mark.skipif(not HAS_RAPID, reason="rapidocr-onnxruntime not installed")
needs_ppocrv5 = pytest.mark.skipif(
    not HAS_PPOCRV5, reason="onnxruntime/pyclipper or PP-OCRv5 models missing (python scripts/fetch_models.py)")


@pytest.fixture
def layout() -> LayoutSpec:
    return LayoutSpec("t", 400, 200, (
        FieldSpec("amount", (0.1, 0.1, 0.6, 0.3), kind="decimal"),
        FieldSpec("label", (0.1, 0.5, 0.9, 0.7), kind="text"),
    ))


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)
