"""Benchmark runner: evaluate a pipeline config on a dataset split."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..data.manifest import Dataset, Sample
from ..engines import OCREngine
from ..io.images import load_image
from ..pipeline import PipelineConfig, RecognitionPipeline
from ..tracking import Run
from .metrics import compute_metrics
from .profiler import ResourceSampler, environment_info

INPUT_MODES = {
    "camera": "camera photo, screen located per config.screen_mode",
    "clean": "pristine rendered screen (synthetic only): upper bound without camera degradation",
}


def run_eval(ds: Dataset, split: str, cfg: PipelineConfig, input_mode: str = "camera",
             limit: int | None = None, engine: OCREngine | None = None,
             samples: list[Sample] | None = None, warmup: int = 1,
             transform: Callable[[np.ndarray, Sample], np.ndarray] | None = None) -> dict[str, Any]:
    """``transform`` (optional) maps each loaded image before recognition, e.g. the physical
    track's cropped-marker masking; it is applied identically to the warm-up samples."""
    if input_mode not in INPUT_MODES:
        raise ValueError(input_mode)
    if input_mode == "clean":
        cfg = cfg.with_overrides(screen_mode="rectified")
    samples = samples if samples is not None else ds.split(split)
    if limit:
        samples = samples[:limit]
    pipe = RecognitionPipeline(cfg, engine=engine)
    layouts = {lid: ds.layouts[lid] for lid in {s.layout_id for s in samples}}

    def load(s: Sample) -> np.ndarray:
        if input_mode == "clean":
            return load_image(ds.root / s.capture["clean_image"])
        return ds.load(s)

    def prep(img: np.ndarray, s: Sample) -> np.ndarray:  # evaluation-only input transform: not timed
        return transform(img, s) if transform is not None else img

    for s in samples[:warmup]:  # exclude one-time model initialisation from latency stats
        pipe.process(prep(load(s), s), layouts[s.layout_id], s.sample_id, s.quad)

    records, timings = [], []
    import time
    with ResourceSampler() as res:
        for s in samples:
            t0 = time.perf_counter()
            img = load(s)
            t_load = (time.perf_counter() - t0) * 1000
            img = prep(img, s)
            rec = pipe.process(img, layouts[s.layout_id], s.sample_id, s.quad)
            rec.timings_ms["load"] = t_load
            rec.timings_ms["end_to_end"] = t_load + rec.timings_ms["total"]
            records.append(rec)
            timings.append(rec.timings_ms)
    metrics, rows = compute_metrics(samples, records, layouts, timings)
    metrics["resources"] = res.report()
    metrics["engine_version"] = pipe.engine.version()
    metrics["input_mode"] = input_mode
    metrics["split"] = split
    metrics["data_source"] = sorted({s.source for s in samples})
    return {"metrics": metrics, "rows": rows, "records": records, "samples": samples, "config": cfg}


def tracked_eval(ds: Dataset, split: str, cfg: PipelineConfig, runs_root: str | Path, name: str | None = None,
                 input_mode: str = "camera", limit: int | None = None, collect_failures: bool = True) -> Path:
    from .failures import analyze_failures
    result = run_eval(ds, split, cfg, input_mode, limit)
    run = Run(runs_root, name or f"{cfg.name}_{split}_{input_mode}")
    run.log_config(cfg.to_dict())
    run.meta.update({"dataset": str(ds.root), "manifest_sha256": ds.manifest_sha256(),
                     "splits_sha256": _sha(ds.root / "splits.json"), "split": split, "input_mode": input_mode,
                     "config_fingerprint": cfg.fingerprint(), "environment": environment_info(),
                     "engine_version": result["metrics"]["engine_version"]})
    run.log_json("metrics.json", result["metrics"])
    run.log_rows("field_rows.jsonl", result["rows"])
    run.log_rows("records.jsonl", [r.to_dict() for r in result["records"]])
    if collect_failures:
        fail = analyze_failures(result["rows"], ds, result["samples"], run.dir / "failures", cfg)
        run.log_json("failures.json", fail)
    m = result["metrics"]
    run.finish({k: m.get(k) for k in ("field_accuracy", "raw_accuracy", "coverage", "accepted_precision",
                                      "confident_incorrect_rate", "record_accuracy", "missing_rate", "mean_cer")}
               | {"split": split, "input_mode": input_mode, "p95_ms": m["latency_ms"].get("end_to_end", {}).get("p95")})
    return run.dir


def _sha(p: Path) -> str | None:
    from ..data.manifest import file_sha256
    return file_sha256(p) if p.exists() else None
