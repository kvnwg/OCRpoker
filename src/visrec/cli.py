"""Command-line interface. Run ``visrec <command> -h`` for details."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


def _print(obj: object) -> None:
    print(json.dumps(obj, indent=1, default=str))


def cmd_engines(a: argparse.Namespace) -> int:
    from .engines import available_engines
    _print(available_engines())
    return 0


def cmd_synth(a: argparse.Namespace) -> int:
    from .data.synth.generate import generate
    cfg = yaml.safe_load(Path(a.config).read_text())
    _print(generate(cfg, a.out))
    return 0


def cmd_validate(a: argparse.Namespace) -> int:
    from .data.manifest import validate_dataset
    rep = validate_dataset(a.dataset, decode_images=not a.fast)
    d = rep.to_dict()
    d["warnings"] = d["warnings"][: a.max_warnings] + (
        [f"... {len(rep.warnings) - a.max_warnings} more"] if len(rep.warnings) > a.max_warnings else [])
    _print(d)
    return 0 if rep.ok else 1


def cmd_split(a: argparse.Namespace) -> int:
    from .data.manifest import Dataset
    from .data.split import SplitConfig, write_splits
    cfg = SplitConfig(seed=a.seed, ood_families=a.ood_families or [], ood_family_fraction=a.ood_fraction,
                      eval_sources=a.eval_sources)
    out = write_splits(Dataset(a.dataset), cfg)
    _print(out["summary"])
    return 0


def parse_overrides(items: list[str] | None) -> dict[str, object]:
    """``["min_confidence=0.9", "engine={name: tesseract}"]`` -> dict; values are parsed as YAML."""
    out: dict[str, object] = {}
    for it in items or []:
        key, sep, val = it.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--set expects KEY=VALUE, got {it!r}")
        out[key.strip()] = yaml.safe_load(val)
    return out


def cmd_eval(a: argparse.Namespace) -> int:
    from .data.manifest import Dataset
    from .eval.runner import tracked_eval
    from .pipeline import PipelineConfig
    cfg = PipelineConfig.load(a.config)
    if a.screen_mode:
        cfg = cfg.with_overrides(screen_mode=a.screen_mode, name=f"{cfg.name}@{a.screen_mode}")
    sets = parse_overrides(a.set)
    if sets:  # config_fingerprint in the run's meta.json reflects the overridden config
        sets.setdefault("name", f"{cfg.name}+set({','.join(sorted(sets))})")
        cfg = cfg.with_overrides(**sets)
    if a.split.startswith("test") and not a.allow_test:
        print("refusing to evaluate on a test split without --allow-test (test splits are for confirmation, "
              "not development)", file=sys.stderr)
        return 2
    d = tracked_eval(Dataset(a.dataset), a.split, cfg, a.runs, a.name, a.input_mode, a.limit)
    m = json.loads((d / "metrics.json").read_text())
    _print({"run": str(d), **{k: m.get(k) for k in (
        "field_accuracy", "raw_accuracy", "coverage", "accepted_precision", "confident_incorrect_rate",
        "missing_rate", "record_accuracy", "mean_cer")}, "latency_end_to_end_ms": m["latency_ms"].get("end_to_end"),
        "resources": m["resources"]})
    return 0


def cmd_textdet(a: argparse.Namespace) -> int:
    from .data.manifest import Dataset
    from .engines import create_engine
    from .eval.textdet import eval_text_detection
    _print(eval_text_detection(Dataset(a.dataset), a.split, create_engine(a.engine), limit=a.limit))
    return 0


def cmd_ablate(a: argparse.Namespace) -> int:
    from .data.manifest import Dataset
    from .eval.ablation import run_ablation
    d = run_ablation(Dataset(a.dataset), a.ablation, a.runs, a.limit)
    print((d / "ablation_report.md").read_text())
    return 0


def _load_rows(run_dir: Path) -> tuple[list[dict], dict]:
    rows = [json.loads(l) for l in open(run_dir / "field_rows.jsonl")]
    meta = json.loads((run_dir / "meta.json").read_text())
    return rows, meta


def cmd_calibrate(a: argparse.Namespace) -> int:
    import numpy as np
    from .checkpoint import save_checkpoint
    from .validate.calibration import HistogramCalibrator, PlattCalibrator
    rows, meta = _load_rows(Path(a.run))
    if meta.get("split", "").startswith("test"):
        print("refusing to fit a calibrator on a test split", file=sys.stderr)
        return 2
    rows = [r for r in rows if r["readable"] and r["raw_conf"] is not None]
    x = np.array([r["raw_conf"] for r in rows]); y = np.array([r["raw_correct"] for r in rows])
    cal = PlattCalibrator.fit(x, y) if a.method == "platt" else HistogramCalibrator.fit(x, y)
    tmp = Path(a.out).with_suffix(".tmp.json")
    cal.save(tmp)
    art = save_checkpoint(tmp, a.out, {"kind": "calibrator", "method": a.method, "fitted_on_run": str(a.run),
                                       "split": meta.get("split"), "n": len(rows),
                                       "engine_version": meta.get("engine_version")})
    tmp.unlink()
    _print({"checkpoint": str(a.out), "artifact": str(art), "params": cal.to_dict(), "n": len(rows)})
    return 0


def cmd_threshold(a: argparse.Namespace) -> int:
    from .eval.metrics import choose_threshold
    rows, meta = _load_rows(Path(a.run))
    if meta.get("split", "").startswith("test"):
        print("refusing to choose a threshold on a test split", file=sys.stderr)
        return 2
    thr = choose_threshold(rows, a.target_precision, a.min_support)
    _print({"run": a.run, "split": meta.get("split"), "target_precision": a.target_precision, "threshold": thr,
            "note": "None means the target is unreachable on this split with this engine/config"})
    return 0


def cmd_recognize(a: argparse.Namespace) -> int:
    """Offline recognition of image files or a prerecorded video."""
    import numpy as np
    from .io.images import IMAGE_EXTS, VIDEO_EXTS, iter_video_frames, load_image
    from .layout import load_layout
    from .output import write_records
    from .pipeline import PipelineConfig, RecognitionPipeline
    cfg = PipelineConfig.load(a.config)
    layout = load_layout(a.layout)
    quad = np.array(json.loads(a.quad), np.float32) if a.quad else None
    if quad is not None:
        cfg = cfg.with_overrides(screen_mode="oracle")
    pipe = RecognitionPipeline(cfg)
    records = []
    for src in a.inputs:
        p = Path(src)
        if p.suffix.lower() in VIDEO_EXTS:
            for fr in iter_video_frames(p, every_n=a.every_n, max_frames=a.max_frames):
                records.append(pipe.process(fr.image, layout, f"{p.name}#{fr.index}", quad))
        elif p.suffix.lower() in IMAGE_EXTS:
            records.append(pipe.process(load_image(p), layout, p.name, quad))
        else:
            print(f"skipping unsupported file {p}", file=sys.stderr)
    if a.fuse and records:
        from .temporal import fuse_records
        records = [fuse_records(records, a.min_votes)]
    if a.out:
        write_records(records, a.out)
    for r in records:
        print(json.dumps(r.to_dict()))
    return 0


def cmd_iqa(a: argparse.Namespace) -> int:
    from .io.images import load_image
    from .quality import assess
    _print({p: assess(load_image(p)).to_dict() for p in a.images})
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="visrec", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("engines", help="list installed OCR engines"); s.set_defaults(fn=cmd_engines)

    s = sub.add_parser("synth", help="generate a synthetic camera-capture dataset")
    s.add_argument("--config", required=True); s.add_argument("--out", required=True); s.set_defaults(fn=cmd_synth)

    s = sub.add_parser("validate", help="validate a dataset manifest")
    s.add_argument("dataset"); s.add_argument("--fast", action="store_true", help="skip image decoding")
    s.add_argument("--max-warnings", type=int, default=20); s.set_defaults(fn=cmd_validate)

    s = sub.add_parser("split", help="write leakage-checked splits.json")
    s.add_argument("dataset"); s.add_argument("--seed", type=int, default=1234)
    s.add_argument("--ood-families", nargs="*"); s.add_argument("--ood-fraction", type=float, default=0.25)
    s.add_argument("--eval-sources", nargs="*", default=None); s.set_defaults(fn=cmd_split)

    s = sub.add_parser("eval", help="tracked benchmark run")
    s.add_argument("dataset"); s.add_argument("--config", required=True); s.add_argument("--split", default="val")
    s.add_argument("--input-mode", default="camera", choices=["camera", "clean"])
    s.add_argument("--screen-mode", choices=["detect", "oracle", "rectified"])
    s.add_argument("--limit", type=int); s.add_argument("--runs", default="runs"); s.add_argument("--name")
    s.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="override a pipeline config key for this run (value parsed as YAML; repeatable), "
                        "e.g. --set min_confidence=0.9 --set calibrator=runs/cal.json")
    s.add_argument("--allow-test", action="store_true"); s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("textdet", help="text-detection recall on rectified screens")
    s.add_argument("dataset"); s.add_argument("--engine", default="rapidocr"); s.add_argument("--split", default="val")
    s.add_argument("--limit", type=int); s.set_defaults(fn=cmd_textdet)

    s = sub.add_parser("ablate", help="independent preprocessing ablations with promotion protocol")
    s.add_argument("dataset"); s.add_argument("--ablation", required=True); s.add_argument("--runs", default="runs")
    s.add_argument("--limit", type=int); s.set_defaults(fn=cmd_ablate)

    s = sub.add_parser("calibrate", help="fit a confidence calibrator on a train/val run")
    s.add_argument("--run", required=True); s.add_argument("--method", choices=["platt", "histogram"], default="platt")
    s.add_argument("--out", required=True); s.set_defaults(fn=cmd_calibrate)

    s = sub.add_parser("threshold", help="choose an acceptance threshold on a train/val run")
    s.add_argument("--run", required=True); s.add_argument("--target-precision", type=float, default=0.99)
    s.add_argument("--min-support", type=int, default=30); s.set_defaults(fn=cmd_threshold)

    s = sub.add_parser("recognize", help="offline recognition of image / video files")
    s.add_argument("inputs", nargs="+"); s.add_argument("--layout", required=True); s.add_argument("--config", required=True)
    s.add_argument("--quad", help="JSON [[x,y]*4] screen corners, if known"); s.add_argument("--out")
    s.add_argument("--every-n", type=int, default=1); s.add_argument("--max-frames", type=int)
    s.add_argument("--fuse", action="store_true", help="multi-frame consensus over all inputs (static content)")
    s.add_argument("--min-votes", type=int, default=2); s.set_defaults(fn=cmd_recognize)

    s = sub.add_parser("iqa", help="image-quality assessment"); s.add_argument("images", nargs="+")
    s.set_defaults(fn=cmd_iqa)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
