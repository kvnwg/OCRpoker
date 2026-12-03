"""Ablation protocol: screen_mode override, fingerprints, test splits touched only by val passers;
``visrec eval --set`` override parsing."""
import json

import pytest
import yaml

import visrec.eval.ablation as ab
from visrec.cli import parse_overrides
from visrec.pipeline import PipelineConfig

BASE = "configs/pipelines/baseline_tesseract.yaml"


def test_load_base_applies_screen_mode():
    plain = ab.load_base({"base": BASE})
    assert plain.screen_mode == "detect" and plain.name == "baseline_tesseract"
    base = ab.load_base({"base": BASE, "screen_mode": "oracle"})
    assert base.screen_mode == "oracle" and base.name == "baseline_tesseract@oracle"
    assert base.fingerprint() != plain.fingerprint()
    v = ab.apply_variant(base, {"name": "+pad", "field_ops_append": [{"op": "pad"}]})
    assert v.screen_mode == "oracle" and v.field_ops == [{"op": "pad"}] and v.name == "baseline_tesseract@oracle+pad"


class _DS:
    root = "fake"

    @staticmethod
    def manifest_sha256() -> str:
        return "0" * 64


def _rows(split: str, good: bool) -> list[dict]:
    # 4 sessions x 2 readable fields; base gets 1 of 2 right per session, "+good" gets both
    return [{"sample_id": f"{split}_s{s}", "session_id": f"{split}_sess{s}", "field": f"f{k}", "readable": True,
             "correct": bool(good or k == 0)} for s in range(4) for k in range(2)]


def test_run_ablation_screen_mode_and_confirmation(tmp_path, monkeypatch):
    calls = []

    def fake_run_eval(ds, split, cfg, mode, limit, engine=None):
        calls.append((split, cfg.name, cfg.screen_mode))
        rows = _rows(split, cfg.name.endswith("+good"))
        acc = sum(r["correct"] for r in rows) / len(rows)
        m = {"field_accuracy": acc, "confident_incorrect_rate": 0.0, "fields_readable": len(rows),
             "latency_ms": {"end_to_end": {"p95": 10.0}}}
        return {"metrics": m, "rows": rows}

    monkeypatch.setattr(ab, "run_eval", fake_run_eval)
    monkeypatch.setattr(ab, "create_engine", lambda name, **kw: object())
    cfg_path = tmp_path / "abl.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "base": BASE, "screen_mode": "oracle", "selection_split": "val",
        "confirm_splits": ["test_id", "test_ood"],
        "criteria": {"min_ci_lo": 0.0, "max_confident_incorrect_increase": 0.005, "max_p95_latency_increase_ms": 150},
        "variants": [{"name": "+same", "hypothesis": "h0", "set": {"field_crop_pad": 0.0}},
                     {"name": "+good", "hypothesis": "h1", "field_ops_append": [{"op": "pad"}]}]}))
    out = ab.run_ablation(_DS(), cfg_path, tmp_path / "runs")
    rep = json.loads((out / "ablation_report.json").read_text())

    assert {mode for _, _, mode in calls} == {"oracle"}
    test_calls = [(split, name) for split, name, _ in calls if split.startswith("test")]
    assert sorted(test_calls) == sorted([("test_id", "baseline_tesseract@oracle"),
                                         ("test_id", "baseline_tesseract@oracle+good"),
                                         ("test_ood", "baseline_tesseract@oracle"),
                                         ("test_ood", "baseline_tesseract@oracle+good")])
    assert rep["screen_mode"] == "oracle" and rep["base"] == "baseline_tesseract@oracle"
    same, good = rep["variants"]
    assert not same["val"]["pass"] and not same["recommend_promotion"] and "test_id" not in same
    assert good["val"]["pass"] and good["recommend_promotion"]
    assert good["fingerprint"] != same["fingerprint"] != rep["base_fingerprint"]


def test_parse_overrides():
    got = parse_overrides(["min_confidence=0.93", "calibrator=runs/c.json",
                           "engine={name: ppocrv5, params: {line_mode: rec_only}}"])
    assert got == {"min_confidence": 0.93, "calibrator": "runs/c.json",
                   "engine": {"name": "ppocrv5", "params": {"line_mode": "rec_only"}}}
    cfg = PipelineConfig.load(BASE).with_overrides(**got)
    assert cfg.min_confidence == 0.93 and cfg.engine["params"]["line_mode"] == "rec_only"
    with pytest.raises(ValueError):
        parse_overrides(["min_confidence"])
    with pytest.raises(ValueError):
        PipelineConfig.load(BASE).with_overrides(**parse_overrides(["no_such_key=1"]))
