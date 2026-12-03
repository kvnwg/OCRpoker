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


def _sealed_guard(ds: object, command: str) -> None:
    from .physical.holdout import SealError, guard_generic_use
    try:
        guard_generic_use(ds, command)
    except SealError as e:
        print(f"refusing: {e}", file=sys.stderr)
        raise SystemExit(2)


def cmd_split(a: argparse.Namespace) -> int:
    from .data.manifest import Dataset
    from .data.split import SplitConfig, write_splits
    cfg = SplitConfig(seed=a.seed, ood_families=a.ood_families or [], ood_family_fraction=a.ood_fraction,
                      eval_sources=a.eval_sources)
    ds = Dataset(a.dataset)
    _sealed_guard(ds, "split")
    out = write_splits(ds, cfg)
    _print(out["summary"])
    return 0


def cmd_eval(a: argparse.Namespace) -> int:
    from .data.manifest import Dataset
    from .eval.runner import tracked_eval
    from .pipeline import PipelineConfig
    cfg = PipelineConfig.load(a.config)
    if a.screen_mode:
        cfg = cfg.with_overrides(screen_mode=a.screen_mode, name=f"{cfg.name}@{a.screen_mode}")
    if a.split.startswith("test") and not a.allow_test:
        print("refusing to evaluate on a test split without --allow-test (test splits are for confirmation, "
              "not development)", file=sys.stderr)
        return 2
    ds = Dataset(a.dataset)
    _sealed_guard(ds, "eval")
    d = tracked_eval(ds, a.split, cfg, a.runs, a.name, a.input_mode, a.limit)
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
    ds = Dataset(a.dataset)
    _sealed_guard(ds, "textdet")
    _print(eval_text_detection(ds, a.split, create_engine(a.engine), limit=a.limit))
    return 0


def cmd_ablate(a: argparse.Namespace) -> int:
    from .data.manifest import Dataset
    from .eval.ablation import run_ablation
    ds = Dataset(a.dataset)
    _sealed_guard(ds, "ablate")
    d = run_ablation(ds, a.ablation, a.runs, a.limit)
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


# ----------------------------------------------------------------------------- physical track
def _wh(v: str) -> tuple[int, int]:
    w, h = v.lower().split("x")
    return int(w), int(h)


def _csv(v: str | None) -> list[str] | None:
    return [x for x in v.split(",") if x] if v else None


def cmd_phys_seal(a: argparse.Namespace) -> int:
    from .physical.holdout import SealError, load_holdout
    try:
        h = load_holdout(a.holdout)
    except SealError as e:
        print(f"SEAL BROKEN: {e}", file=sys.stderr)
        return 3
    _print({"sealed": True, **h.to_dict()})
    return 0


def cmd_phys_deck(a: argparse.Namespace) -> int:
    from .physical.deck import KitConfig, build_deck
    kit = KitConfig.load(a.kit)
    sessions = list(kit.sessions) if a.session == "all" else [a.session]
    over = {"blocks": _csv(a.blocks), "slides_per_family": a.slides_per_family,
            "min_duration_min": a.min_duration_min}
    over = {k: v for k, v in over.items() if v is not None}
    res = []
    for sname in sessions:
        out = Path(a.out) / sname if a.session == "all" else Path(a.out)
        res.append(build_deck(kit, sname, _wh(a.display), out, families_subset=_csv(a.families),
                              overrides=over or None, interval_s=a.interval))
    _print(res)
    return 0


def cmd_phys_checklist(a: argparse.Namespace) -> int:
    from .physical.deck import KitConfig, checklist_markdown
    from .physical.holdout import load_holdout
    kit, h = KitConfig.load(a.kit), load_holdout()
    out = Path(a.out)
    stale = []
    for sname in kit.sessions:
        text = checklist_markdown(kit, sname, h)
        p = out / f"{sname}.md"
        if a.check:
            if not p.exists() or p.read_text() != text:
                stale.append(str(p))
        else:
            out.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
    if a.check and stale:
        print(f"stale checklists (regenerate with `visrec physical checklist`): {stale}", file=sys.stderr)
        return 1
    print(f"checklists {'up to date' if a.check else 'written'} in {out}")
    return 0


def cmd_phys_ingest(a: argparse.Namespace) -> int:
    from .physical.ingest import ingest_session
    rep = ingest_session(a.session_dir, a.out, a.deck, a.kind, detect_stride=a.detect_stride, link=not a.copy,
                         photos_dir=a.photos_dir, videos_dir=a.videos_dir)
    _print({k: rep.get(k) for k in ("uid", "samples", "by_kind", "by_assignment", "by_quad_source", "by_split_role",
                                    "rejects", "reject_reasons", "gt_rms_px", "warnings")})
    return 0 if rep.get("samples") else 1


def cmd_phys_uid(a: argparse.Namespace) -> int:
    from .physical.ingest import Ingestor
    print(Ingestor(a.session_dir, "/nonexistent", a.deck, a.kind).uid)
    return 0


def cmd_phys_merge(a: argparse.Namespace) -> int:
    from .physical.ingest import merge_datasets
    m = merge_datasets(a.datasets, a.out)
    _print({k: m[k] for k in ("uid", "samples", "by_split_role")})
    return 0


def cmd_phys_split(a: argparse.Namespace) -> int:
    import datetime as dt
    from .data.manifest import Dataset
    from .data.split import write_splits
    from .physical.holdout import load_holdout, physical_split_config
    ds = Dataset(a.dataset)
    h = load_holdout(a.holdout)
    early = sorted({str((s.capture or {}).get("capture_date")) for s in ds.samples
                    if s.source == "camera" and dt.date.fromisoformat(str((s.capture or {}).get("capture_date")))
                    < h.sealed_on})
    if early:
        print(f"refusing: camera data captured {early} before the hold-out was sealed ({h.sealed_on})", file=sys.stderr)
        return 2
    out = write_splits(ds, physical_split_config(ds.samples, h, seed=a.seed, val_fraction=a.val_fraction))
    out["holdout"] = h.to_dict()
    (ds.root / "splits.json").write_text(json.dumps(out, indent=1))
    _print({"summary": out["summary"], "seal_sha256": h.seal_sha256})
    return 0


def cmd_phys_evaluate(a: argparse.Namespace) -> int:
    from .physical.evaluate import evaluate_dataset
    s = evaluate_dataset(a.dataset, a.configs, a.report_dir, a.runs, allow_test=a.allow_test,
                         modes=_csv(a.modes), replay_clock=a.replay, window_s=a.window_min * 60.0,
                         max_replay_frames=a.max_replay_frames, deck_dir=a.deck, n_boot=a.n_boot,
                         replay_screen=a.replay_screen)
    print(f"summary: {Path(a.report_dir) / 'summary.md'} ({s['label']})")
    return 0


def cmd_phys_calibrate(a: argparse.Namespace) -> int:
    from .physical.calibrate import BASE_CONFIG, calibrate
    from .physical.holdout import REPO_ROOT
    root = Path(a.dataset)
    uid = json.loads((root / "ingest_report.json").read_text())["uid"]
    out_cfg = Path(a.out_config) if a.out_config else Path(a.config_dir or REPO_ROOT / "configs" / "synth") / f"calibrated_from_{uid}.yaml"
    rep_dir = Path(a.report_dir) if a.report_dir else REPO_ROOT / "reports" / "physical" / uid
    r = calibrate(root, out_cfg, rep_dir, a.deck, a.base_config or BASE_CONFIG, a.n_synth, a.seed, a.media)
    _print({"config": r["config"], "report": str(rep_dir / "calibration.md"), "n_real": r["n_real"],
            "proposed": {k: v.get("proposed") for k, v in r["parameters"].items() if v.get("proposed") is not None}})
    return 0


def cmd_phys_plan(a: argparse.Namespace) -> int:
    from .physical.deck import KitConfig
    from .physical.holdout import load_holdout
    from .physical.stats import estimate_components, plan_kit, plan_markdown
    rho_f, rho_k, p = a.rho_field, a.rho_frame, a.p
    measured = None
    if a.rows:
        rows = [json.loads(l) for l in open(a.rows)]
        measured = estimate_components(rows)
        rho_f = measured["rho_field"] if measured.get("rho_field") is not None else rho_f
        rho_k = measured["rho_frame"] if measured.get("rho_frame") is not None else rho_k
    plan = plan_kit(KitConfig.load(a.kit), load_holdout(), p=p, rho_field=rho_f, rho_frame=rho_k, target=a.target)
    if measured:
        plan["measured_components"] = measured
    print(plan_markdown(plan) if a.markdown else json.dumps(plan, indent=1))
    return 0


def cmd_phys_simulate(a: argparse.Namespace) -> int:
    from .physical.simulate import simulate_session
    t = simulate_session(a.deck, a.out, seed=a.seed, capture_date=a.date, photo_size=_wh(a.photo_size),
                         video_size=_wh(a.video_size), fps=a.fps)
    _print({"session": a.out, "photos": len(t["photos"]), "videos": [v["file"] for v in t["videos"]],
            "label": "SYNTHETIC (simulated capture)"})
    return 0


def _add_physical(sub: argparse._SubParsersAction) -> None:
    ph = sub.add_parser("physical", help="physical-camera validation track (docs/PHYSICAL_TESTING.md)")
    ps = ph.add_subparsers(dest="pcmd", required=True)

    s = ps.add_parser("seal", help="verify the sealed held-out assignment")
    s.add_argument("--holdout"); s.add_argument("--verify", action="store_true", help="(default behaviour)")
    s.set_defaults(fn=cmd_phys_seal)

    s = ps.add_parser("deck", help="build the slideshow deck for one session (or 'all')")
    s.add_argument("--session", required=True, help="S1..S4 or all"); s.add_argument("--display", required=True,
                                                                                  help="monitor resolution, e.g. 2560x1440")
    s.add_argument("--out", required=True); s.add_argument("--kit")
    s.add_argument("--families", help="comma-separated subset (reduced/smoke decks only)")
    s.add_argument("--blocks", help="comma-separated subset of the session's blocks (reduced decks only)")
    s.add_argument("--slides-per-family", type=int); s.add_argument("--min-duration-min", type=float)
    s.add_argument("--interval", type=float, help="timed playback seconds per slide (reduced decks only)")
    s.set_defaults(fn=cmd_phys_deck)

    s = ps.add_parser("checklist", help="write (or --check) the printable per-session checklists")
    s.add_argument("--kit"); s.add_argument("--out", default="docs/physical/checklists")
    s.add_argument("--check", action="store_true"); s.set_defaults(fn=cmd_phys_checklist)

    s = ps.add_parser("ingest", help="session folder -> dataset (markers, timestamps, provenance)")
    s.add_argument("session_dir"); s.add_argument("--out", required=True); s.add_argument("--deck")
    s.add_argument("--kind", choices=["camera", "screen"], default="camera")
    s.add_argument("--photos-dir"); s.add_argument("--videos-dir")
    s.add_argument("--detect-stride", type=int, default=1); s.add_argument("--copy", action="store_true",
                                                                           help="copy media instead of hard-linking")
    s.set_defaults(fn=cmd_phys_ingest)

    s = ps.add_parser("uid", help="print the dataset id ingest would use for a session folder")
    s.add_argument("session_dir"); s.add_argument("--deck"); s.add_argument("--kind", choices=["camera", "screen"],
                                                                           default="camera")
    s.set_defaults(fn=cmd_phys_uid)

    s = ps.add_parser("merge", help="combine ingested session datasets (acceptance run: test_ood spans sessions)")
    s.add_argument("datasets", nargs="+"); s.add_argument("--out", required=True); s.set_defaults(fn=cmd_phys_merge)

    s = ps.add_parser("split", help="splits.json under the sealed hold-out")
    s.add_argument("dataset"); s.add_argument("--holdout"); s.add_argument("--seed", type=int, default=1234)
    s.add_argument("--val-fraction", type=float, default=0.25); s.set_defaults(fn=cmd_phys_split)

    s = ps.add_parser("evaluate", help="evaluate a physical dataset and write summary.{md,json}")
    s.add_argument("dataset"); s.add_argument("--configs", nargs="+", required=True)
    s.add_argument("--report-dir", required=True); s.add_argument("--runs", default="runs")
    s.add_argument("--allow-test", action="store_true", help="owner acceptance run only: evaluate sealed data")
    s.add_argument("--modes", help="comma-separated subset of " + ",".join(
        ("oracle", "detect", "detect_masked", "twin_detect", "twin_oracle", "clean")))
    s.add_argument("--replay", choices=["wall", "virtual", "off"], default="wall")
    s.add_argument("--replay-screen", choices=["oracle", "detect"], default="oracle",
                   help="replay geometry: marker quads from ingest (recognition stage) or natural detection")
    s.add_argument("--window-min", type=float, default=10.0); s.add_argument("--max-replay-frames", type=int)
    s.add_argument("--deck"); s.add_argument("--n-boot", type=int, default=1000)
    s.set_defaults(fn=cmd_phys_evaluate)

    s = ps.add_parser("calibrate", help="capture statistics -> calibrated synthetic camera ranges + comparison report")
    s.add_argument("dataset"); s.add_argument("--deck"); s.add_argument("--out-config")
    s.add_argument("--config-dir", help="default configs/synth (file: calibrated_from_<id>.yaml)")
    s.add_argument("--report-dir"); s.add_argument("--base-config", help="default configs/synth/default.yaml (never modified)")
    s.add_argument("--n-synth", type=int, default=80); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--media", choices=["auto", "all", "photo", "video"], default="auto",
                   help="auto: fit on photos if any (video frames reported only), else on video frames")
    s.set_defaults(fn=cmd_phys_calibrate)

    s = ps.add_parser("plan", help="data-volume plan (assumptions, or ICCs measured from --rows)")
    s.add_argument("--kit"); s.add_argument("--p", type=float, default=0.90)
    s.add_argument("--rho-field", type=float, default=0.2); s.add_argument("--rho-frame", type=float, default=0.6)
    s.add_argument("--target", type=float, default=0.02); s.add_argument("--rows", help="field_rows.jsonl of a physical run")
    s.add_argument("--markdown", action="store_true"); s.set_defaults(fn=cmd_phys_plan)

    s = ps.add_parser("simulate", help="virtual photographer (SYNTHETIC session folder for tests/demos)")
    s.add_argument("--deck", required=True); s.add_argument("--out", required=True); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--date"); s.add_argument("--photo-size", default="1600x1200"); s.add_argument("--video-size", default="960x540")
    s.add_argument("--fps", type=float, default=10.0); s.set_defaults(fn=cmd_phys_simulate)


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

    _add_physical(sub)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
