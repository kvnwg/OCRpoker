"""Build the frozen regression image set and/or record its baseline metrics.

    python scripts/build_regression_set.py generate   # writes tests/regression/frozen (commit it)
    python scripts/build_regression_set.py baseline   # writes tests/regression/baseline_metrics.json

Re-baselining is a deliberate act: commit the new JSON with a RESEARCH_LOG entry
explaining why expected metrics changed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "tests" / "regression" / "frozen"
BASELINE = ROOT / "tests" / "regression" / "baseline_metrics.json"
CONFIGS = ["configs/pipelines/baseline_tesseract.yaml", "configs/pipelines/baseline_rapidocr.yaml"]
KEYS = ["field_accuracy", "raw_accuracy", "coverage", "confident_incorrect_rate", "missing_rate", "record_accuracy"]


def evaluate_all() -> dict:
    from visrec.data.manifest import Dataset
    from visrec.eval.runner import run_eval
    from visrec.pipeline import PipelineConfig
    ds = Dataset(FROZEN)
    out = {}
    for c in CONFIGS:
        cfg = PipelineConfig.load(ROOT / c)
        for mode in ("detect", "oracle"):
            r = run_eval(ds, "all", cfg.with_overrides(screen_mode=mode), samples=ds.samples)
            out[f"{cfg.name}@{mode}"] = {k: r["metrics"][k] for k in KEYS} | {
                "engine_version": r["metrics"]["engine_version"]}
    return out


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "generate":
        from visrec.data.synth.generate import generate
        print(generate(yaml.safe_load((ROOT / "configs/synth/regression.yaml").read_text()), FROZEN))
    elif cmd == "baseline":
        res = evaluate_all()
        BASELINE.write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(res, indent=1))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
