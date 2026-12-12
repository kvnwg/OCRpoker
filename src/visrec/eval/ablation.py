"""Independent ablation of pipeline modifications with a promotion protocol.

Protocol (pre-registered in the ablation config, so criteria cannot be tuned
after seeing results):

1. Every variant = base config + ONE modification. Run base and all variants on
   the *selection* split (val).
2. A variant passes selection if the session-clustered bootstrap 95% CI of its
   field-accuracy delta vs base has lower bound > ``min_ci_lo``, and it does not
   increase the confident-incorrect rate or p95 latency beyond the budgets.
3. Only passing variants are run on the *confirmation* splits (test_id, test_ood).
   A variant is recommended for promotion only if it also passes there.
   Test splits are therefore touched once per candidate, not once per idea.
4. Promotion into the default config is a separate, explicit human step recorded
   in ``configs/promotions.yaml`` and RESEARCH_LOG.md, citing the run directory.

Optional ``screen_mode`` in the ablation config (``detect`` | ``oracle`` | ``rectified``)
overrides the base pipeline's screen mode for base AND every variant, exactly like
``visrec eval --screen-mode``; e.g. ``oracle`` isolates preprocessing from screen detection.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml

from ..data.manifest import Dataset
from ..engines import create_engine
from ..pipeline import PipelineConfig
from ..tracking import Run
from .metrics import paired_cluster_bootstrap
from .runner import run_eval


def apply_variant(base: PipelineConfig, v: dict[str, Any]) -> PipelineConfig:
    d = base.to_dict()
    for key in ("frame_ops", "screen_ops", "field_ops"):
        if f"{key}_append" in v:
            d[key] = list(d[key]) + copy.deepcopy(v[f"{key}_append"])
        if f"{key}_prepend" in v:
            d[key] = copy.deepcopy(v[f"{key}_prepend"]) + list(d[key])
    for k, val in v.get("set", {}).items():
        d[k] = copy.deepcopy(val)
    d["name"] = f"{base.name}{v['name']}"
    return PipelineConfig.from_dict(d)


def load_base(acfg: dict[str, Any]) -> PipelineConfig:
    """Base pipeline of an ablation config, with the optional ``screen_mode`` override applied."""
    base = PipelineConfig.load(acfg["base"])
    mode = acfg.get("screen_mode")
    if mode:
        base = base.with_overrides(screen_mode=mode, name=f"{base.name}@{mode}")
    return base


def _engine_key(cfg: PipelineConfig) -> str:
    return json.dumps(cfg.engine, sort_keys=True)


def _judge(base_m: dict, var_m: dict, boot: dict, crit: dict) -> tuple[bool, list[str]]:
    reasons = []
    if not boot["ci_lo"] > crit.get("min_ci_lo", 0.0):
        reasons.append(f"accuracy CI lower bound {boot['ci_lo']:+.4f} <= {crit.get('min_ci_lo', 0.0)}")
    ci_inc = (var_m["confident_incorrect_rate"] or 0) - (base_m["confident_incorrect_rate"] or 0)
    if ci_inc > crit.get("max_confident_incorrect_increase", 0.0):
        reasons.append(f"confident-incorrect rate +{ci_inc:.4f}")
    lat_b = base_m["latency_ms"]["end_to_end"]["p95"]; lat_v = var_m["latency_ms"]["end_to_end"]["p95"]
    if lat_v - lat_b > crit.get("max_p95_latency_increase_ms", float("inf")):
        reasons.append(f"p95 latency +{lat_v - lat_b:.1f} ms")
    return (not reasons), reasons


def run_ablation(ds: Dataset, ablation_cfg_path: str | Path, runs_root: str | Path,
                 limit: int | None = None) -> Path:
    acfg = yaml.safe_load(Path(ablation_cfg_path).read_text())
    base = load_base(acfg)
    crit = acfg.get("criteria", {})
    sel = acfg.get("selection_split", "val")
    confirm = acfg.get("confirm_splits", ["test_id", "test_ood"])
    mode = acfg.get("input_mode", "camera")
    run = Run(runs_root, f"ablation_{Path(ablation_cfg_path).stem}")
    run.log_config(acfg)
    run.meta.update({"dataset": str(ds.root), "manifest_sha256": ds.manifest_sha256()})

    engines: dict[str, Any] = {}

    def ev(cfg: PipelineConfig, split: str) -> dict[str, Any]:
        k = _engine_key(cfg)
        if k not in engines:
            e = dict(cfg.engine); engines[k] = create_engine(e.pop("name"), **e.get("params", {}))
        return run_eval(ds, split, cfg, mode, limit, engine=engines[k])

    report: dict[str, Any] = {"base": base.name, "base_fingerprint": base.fingerprint(),
                              "screen_mode": base.screen_mode, "selection_split": sel, "criteria": crit,
                              "variants": []}
    base_res = {sel: ev(base, sel)}
    report["base_metrics"] = {sel: _brief(base_res[sel]["metrics"])}
    for v in acfg["variants"]:
        cfg = apply_variant(base, v)
        res = ev(cfg, sel)
        boot = paired_cluster_bootstrap(base_res[sel]["rows"], res["rows"]).to_dict()
        ok, why = _judge(base_res[sel]["metrics"], res["metrics"], boot, crit)
        entry = {"name": v["name"], "hypothesis": v.get("hypothesis", ""), "modification": v,
                 "config_name": cfg.name, "fingerprint": cfg.fingerprint(),
                 sel: {"metrics": _brief(res["metrics"]), "delta_field_accuracy": boot, "pass": ok, "reasons": why}}
        if ok:
            for split in confirm:
                if split not in base_res:
                    base_res[split] = ev(base, split)
                    report["base_metrics"][split] = _brief(base_res[split]["metrics"])
                r2 = ev(cfg, split)
                b2 = paired_cluster_bootstrap(base_res[split]["rows"], r2["rows"]).to_dict()
                ok2, why2 = _judge(base_res[split]["metrics"], r2["metrics"], b2, crit)
                entry[split] = {"metrics": _brief(r2["metrics"]), "delta_field_accuracy": b2, "pass": ok2,
                                "reasons": why2}
            entry["recommend_promotion"] = all(entry[s]["pass"] for s in confirm)
        else:
            entry["recommend_promotion"] = False
        report["variants"].append(entry)
        print(f"[ablation] {v['name']:<28} {sel} Δacc={boot['delta']:+.4f} "
              f"CI[{boot['ci_lo']:+.4f},{boot['ci_hi']:+.4f}] pass={ok}"
              + (f" -> promote={entry['recommend_promotion']}" if ok else ""), flush=True)
    run.log_json("ablation_report.json", report)
    (run.dir / "ablation_report.md").write_text(render_markdown(report))
    run.finish({"variants": len(report["variants"]),
                "recommended": [v["name"] for v in report["variants"] if v["recommend_promotion"]]})
    return run.dir


def _brief(m: dict[str, Any]) -> dict[str, Any]:
    return {k: m.get(k) for k in ("field_accuracy", "raw_accuracy", "coverage", "accepted_precision",
                                  "confident_incorrect_rate", "missing_rate", "record_accuracy", "mean_cer")} | {
        "p95_ms": m["latency_ms"]["end_to_end"]["p95"], "fields_readable": m["fields_readable"],
        "confident_incorrect_rate": m.get("confident_incorrect_rate"), "latency_ms": m["latency_ms"]}


def render_markdown(rep: dict[str, Any]) -> str:
    sel = rep["selection_split"]
    L = [f"# Ablation report — base `{rep['base']}`", "",
         f"Selection split: `{sel}`. Criteria: `{rep['criteria']}`", "",
         "| variant | split | field acc | Δ acc [95% CI] | conf. incorrect | p95 ms | pass |",
         "|---|---|---|---|---|---|---|"]
    for split, bm in rep["base_metrics"].items():
        L.append(f"| (base) | {split} | {bm['field_accuracy']} | — | {bm['confident_incorrect_rate']} | {bm['p95_ms']} | — |")
    for v in rep["variants"]:
        for split in [sel] + [s for s in ("test_id", "test_ood") if s in v]:
            e = v[split]; b = e["delta_field_accuracy"]
            L.append(f"| {v['name']} | {split} | {e['metrics']['field_accuracy']} | {b['delta']:+.4f} "
                     f"[{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}] | {e['metrics']['confident_incorrect_rate']} | "
                     f"{e['metrics']['p95_ms']} | {'yes' if e['pass'] else 'no: ' + '; '.join(e['reasons'])} |")
    L += ["", "Recommended for promotion: " +
          (", ".join(v["name"] for v in rep["variants"] if v["recommend_promotion"]) or "none")]
    return "\n".join(L) + "\n"
