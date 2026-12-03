"""Helper for scripts/m3_benchmark.sh (native Apple Silicon benchmark). Each subcommand runs as its
own process, so the benchmark steps run sequentially and do not share memory.

    python scripts/m3_bench.py env       --out ENV.json --label LABEL
    python scripts/m3_bench.py synth     --config CFG --out DATASET [--quick]
    python scripts/m3_bench.py hashes    DATASET --variant full|quick|frozen --out HASHES.json
    python scripts/m3_bench.py frozen    --config CFG --mode detect|oracle --out DIR [--limit N]
    python scripts/m3_bench.py engines   CONFIG...           (prints the configs whose engine is installed)
    python scripts/m3_bench.py summarize --work WORKDIR --report REPORTDIR --native 0|1 --quick 0|1 ...

Nothing here changes recognition algorithms, metrics or configs: it only orchestrates the existing
`visrec` code and collects provenance. No raw hostname or home path is written to any output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "tests" / "regression" / "frozen"
EXPECTED = ROOT / "configs" / "synth" / "v2_portable.expected.json"
# --quick derives a small dataset from the same config; frames are seeded per (family, session, frame),
# so quick frames are a byte-identical subset of the full dataset's frames on the same platform.
QUICK_OVERRIDES = {"frames_per_session": 1}
KEYS = ["field_accuracy", "raw_accuracy", "record_accuracy", "coverage", "accepted_precision",
        "confident_incorrect_rate", "missing_rate", "mean_cer"]


def _dump(obj: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=str) + "\n")


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def _run(cmd: list[str]) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return (r.stdout or r.stderr).strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# ------------------------------------------------------------------------------------------- env
def cmd_env(a: argparse.Namespace) -> int:
    from importlib import metadata

    from visrec.eval.profiler import environment_info
    from visrec.tracking import git_state
    info: dict[str, Any] = {"label": a.label, "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    env = environment_info()
    info["platform"] = env
    info["os"] = {"system": platform.system(), "release": platform.release(), "machine": platform.machine()}
    if platform.system() == "Darwin":
        info["os"]["macos_version"] = platform.mac_ver()[0] or _run(["sw_vers", "-productVersion"])
        info["os"]["macos_build"] = _run(["sw_vers", "-buildVersion"])
        info["chip"] = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        mem = _run(["sysctl", "-n", "hw.memsize"])
        info["ram_gb"] = round(int(mem) / 2**30, 1) if mem and mem.isdigit() else None
        info["cpu_perf_cores"] = _run(["sysctl", "-n", "hw.perflevel0.physicalcpu"])
        info["cpu_eff_cores"] = _run(["sysctl", "-n", "hw.perflevel1.physicalcpu"])
        # Rosetta check: 1 means this process is translated x86_64 (not native)
        info["rosetta_translated"] = _run(["sysctl", "-n", "sysctl.proc_translated"])
    else:
        model = None
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    model = line.split(":", 1)[1].strip(); break
        except OSError:
            pass
        info["chip"] = model
        info["ram_gb"] = env.get("memory_gb")
    info["python"] = {"version": platform.python_version(), "implementation": platform.python_implementation(),
                      "arch": platform.machine()}
    pkgs = {}
    for line in (ROOT / "requirements.lock").read_text().splitlines():
        line = line.split(";")[0].strip()
        if not line or line.startswith("#") or "==" not in line:
            continue
        name, pinned = line.split("==", 1)
        try:
            pkgs[name] = {"pinned": pinned, "installed": metadata.version(name)}
        except metadata.PackageNotFoundError:
            pkgs[name] = {"pinned": pinned, "installed": None}
    info["packages"] = pkgs
    info["packages_match_lock"] = all(v["installed"] == v["pinned"] for v in pkgs.values()
                                      if v["installed"] is not None)
    try:
        import onnxruntime
        info["onnxruntime_providers"] = onnxruntime.get_available_providers()
    except Exception as e:  # pragma: no cover
        info["onnxruntime_providers"] = f"unavailable: {e}"
    tess = shutil.which("tesseract")
    info["tesseract"] = (_run([tess, "--version"]) or "").splitlines()[0] if tess else None
    info["tesseract_omp_thread_limit"] = os.environ.get("OMP_THREAD_LIMIT")
    info["git"] = git_state(ROOT)
    try:
        from visrec.engines import available_engines
        info["engines"] = available_engines()
    except Exception as e:  # pragma: no cover
        info["engines"] = f"error: {e}"
    _dump(info, a.out)
    return 0


# ------------------------------------------------------------------------------------------- synth
def cmd_synth(a: argparse.Namespace) -> int:
    from visrec.data.synth.generate import generate
    out = Path(a.out)
    if (out / "manifest.jsonl").exists():
        print(f"dataset exists, reusing: {out.name}")
        return 0
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.quick:
        cfg.update(QUICK_OVERRIDES)
    t0 = time.perf_counter()
    res = generate(cfg, out)
    res["generate_wall_s"] = round(time.perf_counter() - t0, 1)
    print(json.dumps(res))
    return 0


# ------------------------------------------------------------------------------------------- hashes
def dataset_hashes(root: Path) -> dict[str, Any]:
    """manifest SHA-256 + SHA-256 of the sorted per-image list ("<sha256>  <relpath>" lines, the
    `sha256sum` format) over images/ and clean/ + families.json SHA-256 (embeds the font file hashes)."""
    lines = []
    for sub in ("images", "clean"):
        d = root / sub
        if d.is_dir():
            for p in d.rglob("*"):
                if p.is_file():
                    lines.append((p.relative_to(root).as_posix(), _sha_file(p)))
    lines.sort()
    listing = "".join(f"{h}  {rel}\n" for rel, h in lines)
    fam = root / "families.json"
    return {"manifest_sha256": _sha_file(root / "manifest.jsonl"),
            "media_sha_list_sha256": hashlib.sha256(listing.encode()).hexdigest(),
            "families_json_sha256": _sha_file(fam) if fam.exists() else None,
            "n_media_files": len(lines)}


def cmd_hashes(a: argparse.Namespace) -> int:
    got = dataset_hashes(Path(a.dataset))
    exp_all = json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {}
    exp = exp_all.get(a.variant)
    res: dict[str, Any] = {"variant": a.variant, "computed": got, "expected": exp,
                           "expected_source": exp_all.get("reference_platform")}
    if not exp:
        res["status"] = "no_reference"
    else:
        checks = {k: got.get(k) == exp.get(k) for k in ("manifest_sha256", "media_sha_list_sha256",
                                                        "families_json_sha256") if k in exp}
        res["checks"] = checks
        res["status"] = "bit-identical" if all(checks.values()) else "differs"
        if res["status"] == "differs":
            res["note"] = ("differs from the Linux reference. Expected on another platform when OpenCV / "
                           "libjpeg / FreeType builds differ (warps, JPEG encoding, glyph rasterisation). "
                           "Results on this dataset are still valid on this machine but are NOT on "
                           "byte-identical inputs to the Linux reference.")
            if not checks.get("families_json_sha256", True):
                res["note"] += " families.json differs too: fonts or family sampling differ (investigate)."
    print(f"{a.variant}: {res['status']}")
    _dump(res, a.out)
    return 0


# ------------------------------------------------------------------------------------------- engines
def cmd_engines(a: argparse.Namespace) -> int:
    """Print the configs whose engine can be created here; explain each skipped one on stderr."""
    from visrec.engines import EngineUnavailable, create_engine
    for c in a.configs:
        eng = (yaml.safe_load(Path(c).read_text()).get("engine") or {}).get("name")
        try:
            create_engine(eng)
        except EngineUnavailable as e:
            if eng == "ppocrv5":
                reason = ("PP-OCRv5 models not fetched (or hash mismatch); to include it run "
                          "`.venv-m3/bin/python scripts/fetch_models.py` once, then re-run")
            else:  # no absolute paths in reports (they can contain the user name)
                reason = str(e).replace(str(ROOT), "<repo>").replace(str(Path.home()), "~")
            print(f"skipped {c}: engine '{eng}' unavailable: {reason}", file=sys.stderr)
            continue
        except Exception as e:  # pragma: no cover - unknown engine name etc.
            msg = str(e).replace(str(ROOT), "<repo>").replace(str(Path.home()), "~")
            print(f"skipped {c}: engine '{eng}' failed to load: {msg}", file=sys.stderr)
            continue
        print(c)
    return 0


# ------------------------------------------------------------------------------------------- frozen
def cmd_frozen(a: argparse.Namespace) -> int:
    from visrec.data.manifest import Dataset
    from visrec.eval.runner import run_eval
    from visrec.pipeline import PipelineConfig
    ds = Dataset(FROZEN)
    cfg = PipelineConfig.load(a.config)
    cfg = cfg.with_overrides(screen_mode=a.mode)
    samples = ds.samples[: a.limit] if a.limit else ds.samples
    t0 = time.perf_counter()
    r = run_eval(ds, "all", cfg, samples=samples)
    m = r["metrics"]
    m["step_wall_s"] = round(time.perf_counter() - t0, 2)
    m["config_name"] = cfg.name
    m["config_fingerprint"] = cfg.fingerprint()
    m["screen_mode"] = a.mode
    m["suite"] = "frozen_regression"
    m["n_samples"] = len(samples)
    _dump(m, Path(a.out) / "metrics.json")
    print(json.dumps({k: m.get(k) for k in KEYS} | {"p95_ms": m["latency_ms"].get("end_to_end", {}).get("p95")}))
    return 0


# ------------------------------------------------------------------------------------------- summarize
def _fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}".rstrip("0").rstrip(".") if nd else f"{x:.0f}"
    return str(x)


def _row(m: dict[str, Any], suite: str, cfg: str, mode: str, run_ref: str) -> dict[str, Any]:
    lat = (m.get("latency_ms") or {}).get("end_to_end") or {}
    res = m.get("resources") or {}
    return {"suite": suite, "config": cfg, "screen_mode": mode, "split": m.get("split"),
            "records": m.get("records"), "fields_readable": m.get("fields_readable"),
            **{k: m.get(k) for k in KEYS},
            "latency_ms_end_to_end": {k: lat.get(k) for k in ("p50", "p95", "p99", "mean", "n")},
            "peak_rss_mb_incl_children": res.get("peak_rss_mb_incl_children"),
            "cpu_util_cores": res.get("cpu_util_cores"), "cpu_util_pct_of_machine": res.get("cpu_util_pct_of_machine"),
            "wall_s": res.get("wall_s"), "gpu_util": res.get("gpu_util", "not_measured"),
            "engine_version": m.get("engine_version"), "run": run_ref}


def cmd_summarize(a: argparse.Namespace) -> int:
    work, report = Path(a.work), Path(a.report)
    st = {"native": a.native == 1, "quick": a.quick == 1, "run_id": a.run_id, "host_id": a.host_id,
          "started_utc": a.started, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    st["steps"] = []
    if (work / "steps.tsv").exists():
        for line in (work / "steps.tsv").read_text().splitlines():
            name, wall, status = (line.split("\t") + ["", ""])[:3]
            st["steps"].append({"name": name, "wall_s": float(wall) if wall else None, "status": status})
    env = json.loads((work / "env.json").read_text())
    native = st["native"]
    label = "NATIVE macOS arm64" if native else f"NON-NATIVE ({env['os']['system']} {env['os']['machine']}, forced) — NOT an Apple Silicon result"
    rows: list[dict[str, Any]] = []
    for p in sorted((work / "frozen").glob("*/metrics.json")):
        m = json.loads(p.read_text())
        rows.append(_row(m, "frozen_regression", m["config_name"], m["screen_mode"],
                         p.parent.relative_to(work).as_posix()))
    for p in sorted((work / "v2_runs").glob("*/metrics.json")):
        m = json.loads(p.read_text())
        cfg = yaml.safe_load((p.parent / "config.yaml").read_text())
        rows.append(_row(m, "v2_portable" + ("_quick" if st["quick"] else ""), cfg["name"].split("@")[0],
                         cfg.get("screen_mode"), p.parent.relative_to(work).as_posix()))
    textdet = []
    for p in sorted((work / "textdet").glob("*.json")):
        try:
            textdet.append(json.loads(p.read_text()))
        except json.JSONDecodeError:
            textdet.append({"engine": p.stem, "error": "unparseable output"})
    hashes = {p.stem: json.loads(p.read_text()) for p in sorted((work / "hashes").glob("*.json"))}
    skipped = [l for l in ((work / "skipped_configs.txt").read_text().splitlines()
               if (work / "skipped_configs.txt").exists() else []) if l.strip()]
    steps = st.get("steps", [])
    total_s = sum(s.get("wall_s") or 0 for s in steps)
    pk = [r["peak_rss_mb_incl_children"] for r in rows if isinstance(r["peak_rss_mb_incl_children"], (int, float))]
    summary = {
        "label": label, "native": native, "mode": "quick (smoke test, NOT a benchmark)" if st["quick"] else "full",
        "data": "SYNTHETIC (frozen regression set + v2_portable). Says nothing about real camera captures.",
        "run_id": st["run_id"], "started_utc": st["started_utc"], "finished_utc": st.get("finished_utc"),
        "host_id": st["host_id"], "host_id_note": "salted SHA-256 of the hostname; the raw hostname is never stored",
        "environment": {
            "os": env.get("os"), "chip": env.get("chip"), "ram_gb": env.get("ram_gb"),
            "cpu_count": env["platform"].get("cpu_count"), "python": env.get("python"),
            "rosetta_translated": env.get("rosetta_translated"),
            "packages": {k: v["installed"] for k, v in env.get("packages", {}).items()},
            "packages_match_lock": env.get("packages_match_lock"),
            "onnxruntime_providers": env.get("onnxruntime_providers"), "tesseract": env.get("tesseract"),
            "engines": env.get("engines"), "git": env.get("git"),
        },
        "dataset_hashes": {k: {"status": v["status"], **v["computed"]} for k, v in hashes.items()},
        "headline_field_accuracy": {f"{r['suite']}|{r['split']}|{r['config']}@{r['screen_mode']}": r["field_accuracy"] for r in rows},
        "results": rows, "textdet": textdet,
        "peak_rss_mb_max_over_runs": max(pk) if pk else None,
        "gpu_util": "not_measured", "ane_util": "not_measured",
        "skipped_configs": skipped, "steps": steps, "total_wall_s": round(total_s, 1),
    }
    report.mkdir(parents=True, exist_ok=True)
    _dump(summary, report / "summary.json")

    L = [f"# visrec benchmark — {label}", ""]
    if not native:
        L += ["> **NON-NATIVE RUN.** Forced with `--force` on a non-Apple-Silicon host. These numbers are not "
              "M3/macOS numbers and must never be reported as such.", ""]
    if st["quick"]:
        L += ["> **QUICK MODE**: a handful of samples, a smoke test of the script. Not a benchmark.", ""]
    L += ["All data is **SYNTHETIC** (frozen regression set and `v2_portable`). Nothing here predicts accuracy on "
          "real camera captures. GPU / Neural Engine utilisation: **not_measured**.", "",
          f"- Run ID: `{st['run_id']}` (host id `{st['host_id']}` = salted hostname hash)",
          f"- Started / finished (UTC): {st['started_utc']} / {st.get('finished_utc')}",
          f"- Git commit: `{(env.get('git') or {}).get('commit')}` (dirty src/configs: {(env.get('git') or {}).get('dirty')})",
          f"- Total wall time of benchmark steps: {total_s / 60:.1f} min", "",
          "## Environment", "", "| item | value |", "|---|---|"]
    e = summary["environment"]
    osd = e["os"] or {}
    for k, v in [("label", label), ("OS", f"{osd.get('system')} {osd.get('macos_version') or osd.get('release')} "
                                          f"{osd.get('macos_build') or ''} ({osd.get('machine')})"),
                 ("chip", e["chip"]), ("RAM (GB)", e["ram_gb"]), ("logical CPUs", e["cpu_count"]),
                 ("Rosetta-translated", e["rosetta_translated"]),
                 ("Python", f"{e['python']['version']} ({e['python']['arch']})"),
                 ("tesseract", e["tesseract"]), ("onnxruntime providers", e["onnxruntime_providers"]),
                 ("engines", e["engines"]), ("packages match requirements.lock", e["packages_match_lock"])]:
        L.append(f"| {k} | {v} |")
    L += ["", "<details><summary>package versions</summary>", "", "| package | version |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in e["packages"].items()]
    L += ["", "</details>", "", "## Dataset hashes", "",
          "`bit-identical` = same bytes as the Linux reference in `configs/synth/v2_portable.expected.json`. "
          "`differs` is possible on macOS (different OpenCV / libjpeg / FreeType builds) and is reported, "
          "not treated as a failure.", "", "| dataset | status | manifest sha256 | media list sha256 | files |",
          "|---|---|---|---|---|"]
    for k, v in summary["dataset_hashes"].items():
        L.append(f"| {k} | **{v['status']}** | `{v['manifest_sha256'][:16]}…` | `{v['media_sha_list_sha256'][:16]}…` "
                 f"| {v['n_media_files']} |")
    L += ["", "## Results", "",
          "Headline metric: `field_accuracy` (accepted and correct / readable labelled fields). Latency = "
          "end-to-end per image (load + pipeline), warm-up image excluded. Peak RSS includes child processes "
          "(Tesseract), sampled every 50 ms. CPU util = CPU-seconds / wall-seconds (1.0 = one core busy).", "",
          "| suite | split | config | screen | images | field acc | raw acc | record acc | coverage | conf.-incorrect "
          "| p50 ms | p95 ms | p99 ms | peak RSS MB | CPU cores | CPU % machine | GPU |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lat = r["latency_ms_end_to_end"]
        L.append(f"| {r['suite']} | {r['split']} | {r['config']} | {r['screen_mode']} | {r['records']} | {_fmt(r['field_accuracy'])} "
                 f"| {_fmt(r['raw_accuracy'])} | {_fmt(r['record_accuracy'])} | {_fmt(r['coverage'])} "
                 f"| {_fmt(r['confident_incorrect_rate'])} | {_fmt(lat['p50'], 1)} | {_fmt(lat['p95'], 1)} "
                 f"| {_fmt(lat['p99'], 1)} | {_fmt(r['peak_rss_mb_incl_children'], 1)} | {_fmt(r['cpu_util_cores'], 2)} "
                 f"| {_fmt(r['cpu_util_pct_of_machine'], 1)} | {r['gpu_util']} |")
    if textdet:
        L += ["", "### Text detection (rectified screens, recall only)", "",
              "| engine | split | images | field recall | small-text recall | det/image | p50 ms | p95 ms | p99 ms |",
              "|---|---|---|---|---|---|---|---|---|"]
        for t in textdet:
            lat = t.get("latency_ms") or {}
            L.append(f"| {t.get('engine')} | {t.get('split')} | {t.get('images')} | {_fmt(t.get('field_recall'))} "
                     f"| {_fmt(t.get('small_text_recall(<12px)'))} | {t.get('detections_per_image')} "
                     f"| {_fmt(lat.get('p50'), 1)} | {_fmt(lat.get('p95'), 1)} | {_fmt(lat.get('p99'), 1)} |")
    if skipped:
        L += ["", "### Skipped configs", ""] + [f"- {x}" for x in skipped]
    L += ["", "## Steps", "", "| step | wall s | status |", "|---|---|---|"]
    L += [f"| {s['name']} | {s.get('wall_s')} | {s.get('status')} |" for s in steps]
    L += ["", f"Local run directories (not committed; relative to `{work.as_posix()}/`): "
          + ", ".join(f"`{r['run']}`" for r in rows), "",
          "Peak RSS over all runs: " + _fmt(summary["peak_rss_mb_max_over_runs"], 1) + " MB.", ""]
    (report / "summary.md").write_text("\n".join(L))
    print(report / "summary.md")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("env"); s.add_argument("--out", required=True); s.add_argument("--label", required=True)
    s.set_defaults(fn=cmd_env)
    s = sub.add_parser("synth"); s.add_argument("--config", required=True); s.add_argument("--out", required=True)
    s.add_argument("--quick", action="store_true"); s.set_defaults(fn=cmd_synth)
    s = sub.add_parser("hashes"); s.add_argument("dataset"); s.add_argument("--variant", required=True)
    s.add_argument("--out", required=True); s.set_defaults(fn=cmd_hashes)
    s = sub.add_parser("engines"); s.add_argument("configs", nargs="+"); s.set_defaults(fn=cmd_engines)
    s = sub.add_parser("frozen"); s.add_argument("--config", required=True)
    s.add_argument("--mode", required=True, choices=["detect", "oracle"]); s.add_argument("--out", required=True)
    s.add_argument("--limit", type=int); s.set_defaults(fn=cmd_frozen)
    s = sub.add_parser("summarize"); s.add_argument("--work", required=True); s.add_argument("--report", required=True)
    s.add_argument("--native", type=int, required=True); s.add_argument("--quick", type=int, required=True)
    s.add_argument("--run-id", required=True); s.add_argument("--host-id", required=True)
    s.add_argument("--started", required=True); s.set_defaults(fn=cmd_summarize)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
