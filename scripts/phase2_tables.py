#!/usr/bin/env python
"""Render BENCHMARKS.md tables from `visrec` run directories (no numbers are typed by hand).

    python scripts/phase2_tables.py eval runs/*_p2_*_val_*            # tracked `visrec eval` runs
    python scripts/phase2_tables.py ablation runs/*_ablation_phase2_tesseract
    python scripts/phase2_tables.py confidence runs/*_p2_tesseract_*cal*  # ECE raw vs calibrated

Every row names its run directory. Formatting only: values are copied from metrics.json /
ablation_report.json, rounded as stored.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

BUCKETS = ["0-8px", "8-12px", "12-16px", "16-24px", "24-infpx"]


def _f(x: Any, nd: int = 3) -> str:
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _sub(m: dict[str, Any] | None) -> str:
    if not m or not m.get("fields_readable"):
        return "—"
    return f"{_f(m['field_accuracy'])} ({m['fields_readable']})"


def _load(d: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    return json.loads((d / "metrics.json").read_text()), json.loads((d / "meta.json").read_text())


def cmd_eval(dirs: list[Path]) -> None:
    rows = [(d, *_load(d)) for d in dirs]
    print("| run | fingerprint | n fields | field acc | raw acc | coverage | acc. precision | conf.-incorrect "
          "| missing | record acc | CER | ECE |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d, m, meta in rows:
        print(f"| `{d.name}` | `{meta.get('config_fingerprint')}` | {m['fields_readable']} | {_f(m['field_accuracy'])} "
              f"| {_f(m['raw_accuracy'])} | {_f(m['coverage'])} | {_f(m['accepted_precision'])} "
              f"| {_f(m['confident_incorrect_rate'])} | {_f(m['missing_rate'])} | {_f(m['record_accuracy'])} "
              f"| {_f(m['mean_cer'])} | {_f(m['calibration']['ece'])} |")
    print()
    print("| run | numeric acc (n) | text acc (n) | <8 | 8-12 | 12-16 | 16-24 | 24+ px acc (n) |")
    print("|---|---|---|---|---|---|---|---|")
    for d, m, _ in rows:
        print(f"| `{d.name}` | {_sub(m['numeric'])} | {_sub(m['text'])} | "
              + " | ".join(_sub(m["by_text_px"].get(b)) for b in BUCKETS) + " |")
    print()
    print("| run | screen found | IoU mean | IoU≥0.95 | e2e p50/p95/p99 ms | peak RSS MB | CPU cores (util %) |")
    print("|---|---|---|---|---|---|---|")
    for d, m, _ in rows:
        sd = m.get("screen_detection") or {}
        lat = m["latency_ms"]["end_to_end"]
        r = m["resources"]
        print(f"| `{d.name}` | {_f(sd.get('found_rate'))} | {_f(sd.get('iou_mean'))} | {_f(sd.get('iou_ge_0.95_rate'))} "
              f"| {lat['p50']}/{lat['p95']}/{lat['p99']} | {r['peak_rss_mb_incl_children']} "
              f"| {r['cpu_util_cores']} ({r['cpu_util_pct_of_machine']}) |")


def _delta(e: dict[str, Any] | None) -> str:
    if not e:
        return "not run"
    b = e["delta_field_accuracy"]
    return f"{b['delta']:+.4f} [{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}]"


def cmd_ablation(dirs: list[Path]) -> None:
    for d in dirs:
        rep = json.loads((d / "ablation_report.json").read_text())
        sel = rep["selection_split"]
        bm = rep["base_metrics"]
        print(f"`{d.name}`: base `{rep['base']}` (fingerprint `{rep.get('base_fingerprint')}`), "
              f"screen_mode `{rep.get('screen_mode')}`; base {sel}: field acc {_f(bm[sel]['field_accuracy'])}, "
              f"conf.-incorrect {_f(bm[sel]['confident_incorrect_rate'])}, p95 {bm[sel]['p95_ms']} ms, "
              f"{bm[sel]['fields_readable']} readable fields"
              + "".join(f"; base {s}: field acc {_f(bm[s]['field_accuracy'])}, conf.-incorrect "
                        f"{_f(bm[s]['confident_incorrect_rate'])}" for s in bm if s != sel) + ".")
        print()
        print(f"| variant | fingerprint | {sel} field acc | Δ acc [95% CI] | Δ conf.-incorrect | Δ p95 ms "
              f"| {sel} pass | test_id Δ acc [95% CI] | test_ood Δ acc [95% CI] | recommend |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for v in rep["variants"]:
            e = v[sel]
            dci = (e["metrics"]["confident_incorrect_rate"] or 0) - (bm[sel]["confident_incorrect_rate"] or 0)
            dlat = e["metrics"]["p95_ms"] - bm[sel]["p95_ms"]
            why = "yes" if e["pass"] else "no: " + "; ".join(e["reasons"])
            conf = []
            for s in ("test_id", "test_ood"):
                if s in v:
                    conf.append(_delta(v[s]) + ("" if v[s]["pass"] else " (fail: " + "; ".join(v[s]["reasons"]) + ")"))
                else:
                    conf.append("not run")
            print(f"| {v['name']} | `{v.get('fingerprint')}` | {_f(e['metrics']['field_accuracy'])} | {_delta(e)} "
                  f"| {dci:+.4f} | {dlat:+.1f} | {why} | {conf[0]} | {conf[1]} "
                  f"| {'**yes**' if v['recommend_promotion'] else 'no'} |")
        print()


def cmd_confidence(dirs: list[Path]) -> None:
    print("| run | split | min_confidence | calibrator | field acc | coverage | acc. precision | conf.-incorrect "
          "| ECE raw score | ECE after calibrator | Brier raw / cal |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for d in dirs:
        m, meta = _load(d)
        c = yaml.safe_load((d / "config.yaml").read_text())
        print(f"| `{d.name}` | {meta.get('split')} | {c.get('min_confidence')} | {'yes' if c.get('calibrator') else 'no'} "
              f"| {_f(m['field_accuracy'])} | {_f(m['coverage'])} | {_f(m['accepted_precision'])} "
              f"| {_f(m['confident_incorrect_rate'])} | {_f(m['calibration_raw']['ece'])} "
              f"| {_f(m['calibration']['ece']) if c.get('calibrator') else '—'} "
              f"| {_f(m['calibration_raw']['brier'])} / {_f(m['calibration']['brier']) if c.get('calibrator') else '—'} |")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["eval", "ablation", "confidence"])
    ap.add_argument("dirs", nargs="+", type=Path)
    a = ap.parse_args()
    {"eval": cmd_eval, "ablation": cmd_ablation, "confidence": cmd_confidence}[a.kind](a.dirs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
