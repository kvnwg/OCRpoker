"""Regression gate: pipeline accuracy on the frozen benchmark must not degrade.

Tolerances absorb engine-version noise across platforms (e.g. Homebrew vs apt
Tesseract builds). A failure here means: investigate, then either fix the
regression or re-baseline deliberately (scripts/build_regression_set.py baseline)
with a RESEARCH_LOG entry.
"""
import json
from pathlib import Path

import pytest

from tests.conftest import HAS_RAPID, HAS_TESS

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "tests/regression/baseline_metrics.json"
FROZEN = ROOT / "tests/regression/frozen"

ACC_TOL = 0.03          # absolute drop allowed in accuracy-type metrics
CI_TOL = 0.01           # absolute rise allowed in confident-incorrect rate

pytestmark = [pytest.mark.regression,
              pytest.mark.skipif(not (HAS_TESS and HAS_RAPID), reason="needs both OCR engines"),
              pytest.mark.skipif(not BASELINE.exists(), reason="no regression baseline recorded")]


@pytest.fixture(scope="module")
def current():
    import importlib.util
    spec = importlib.util.spec_from_file_location("brs", ROOT / "scripts/build_regression_set.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.evaluate_all()


def test_frozen_set_unchanged():
    from visrec.data.manifest import file_sha256
    meta = json.loads(BASELINE.read_text())
    assert "_manifest_sha256" not in meta or file_sha256(FROZEN / "manifest.jsonl") == meta["_manifest_sha256"]


@pytest.mark.parametrize("key", ["field_accuracy", "raw_accuracy", "record_accuracy"])
def test_no_accuracy_regression(current, key):
    base = json.loads(BASELINE.read_text())
    for name, m in base.items():
        if name.startswith("_"):
            continue
        assert current[name][key] >= m[key] - ACC_TOL, f"{name}.{key}: {current[name][key]} < {m[key]} - {ACC_TOL}"


def test_no_confident_incorrect_regression(current):
    base = json.loads(BASELINE.read_text())
    for name, m in base.items():
        if name.startswith("_"):
            continue
        assert current[name]["confident_incorrect_rate"] <= m["confident_incorrect_rate"] + CI_TOL, name
