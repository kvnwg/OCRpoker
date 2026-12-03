"""Per-session evaluation of an ingested physical dataset -> reports/physical/<id>/summary.{md,json}.

Evaluation sets: ``dev`` = train + val. The sealed sets (test_id = the held-out session, test_ood =
held-out families) are evaluated only with ``allow_test`` (the owner's acceptance run); otherwise
only their sample counts are reported.

Modes (each a tracked run under ``runs/``):

oracle          marker-derived quad (geometry errors excluded): recognition quality
detect          natural screen detection on the raw photo/frame. BIASED by the marker ring (a white
                frame around the content is an edge no real interface has)
detect_masked   "cropped-marker" path: the ring is painted over with the surround colour measured
                in the image, feathered with the measured edge blur; approximate, every sample
twin_detect     marker-free twin photos (tripod, quad transferred and verified): the unbiased
                natural-detection reference, stills only
twin_oracle     twins with the transferred quad (does the ring change recognition, e.g. exposure?)
clean           the pristine render of the same slides (no camera): upper bound
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..data.manifest import Dataset, Sample, file_sha256
from ..engines import EngineUnavailable, create_engine
from ..eval.metrics import field_rows
from ..eval.profiler import environment_info
from ..eval.runner import run_eval
from ..geometry.screen import quad_iou
from ..pipeline import PipelineConfig, RecognitionPipeline
from ..tracking import Run
from .alignment import Alignment, BlockSchedule
from .holdout import load_holdout
from .markers import polygon_visible_fraction, project
from .replay import SEALED, replay, replay_metrics
from .stats import cluster_bootstrap_ci, estimate_components, plan_kit

MODES = ("oracle", "detect", "detect_masked", "twin_detect", "twin_oracle", "clean")
HEADLINE = ("field_accuracy", "record_accuracy", "raw_accuracy", "coverage", "accepted_precision",
            "confident_incorrect_rate", "confident_incorrect_count", "missing_rate", "mean_cer",
            "fields_readable", "fields_unreadable", "unreadable_accepted_rate")


# ----------------------------------------------------------------------------- cropped-marker mask
def _poly_mask(shape: tuple[int, int], poly: np.ndarray) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly, np.float64) * 16).astype(np.int32)], 255, lineType=cv2.LINE_AA, shift=4)
    return m


def edge_sigma(img: np.ndarray, ring_quad: np.ndarray, n_per_side: int = 7) -> float | None:
    """Blur of the physical ring/surround edge (sigma of a Gaussian edge spread, 10-90% rise / 2.563)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
    q = np.asarray(ring_quad, np.float64)
    c = q.mean(0)
    sig = []
    for k in range(4):
        a, b = q[k], q[(k + 1) % 4]
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 20:
            continue
        n = np.array([d[1], -d[0]]) / L
        if np.dot(n, (a + b) / 2 - c) < 0:
            n = -n                       # outward normal
        half = max(6.0, 0.012 * L)
        ts = np.linspace(-half, half, 41)
        for u in np.linspace(0.42, 0.58, n_per_side):   # middle of the side, between the data tags
            p = a + u * d
            xs = (p[0] + ts * n[0]).astype(np.float32)[None]; ys = (p[1] + ts * n[1]).astype(np.float32)[None]
            prof = cv2.remap(gray, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
            inside, outside = float(np.median(prof[:8])), float(np.median(prof[-8:]))
            if inside - outside < 20:
                continue
            y = (prof - outside) / (inside - outside)          # 1 inside (white ring) -> 0 outside
            try:
                t90 = ts[np.where(y >= 0.9)[0].max()]
                t10 = ts[np.where(y <= 0.1)[0].min()]
            except ValueError:
                continue
            rise = t10 - t90
            if rise > 0:
                sig.append(rise / 2.563)
    return float(np.median(sig)) if sig else None


def _inset(q: np.ndarray, d: float) -> np.ndarray:
    """Quad with every edge moved inward by ``d`` pixels (corners = intersections of the moved edges)."""
    q = np.asarray(q, np.float64)
    c = q.mean(0)
    lines = []
    for k in range(4):
        a, b = q[k], q[(k + 1) % 4]
        t = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        n = np.array([-t[1], t[0]])
        if np.dot(n, c - a) < 0:
            n = -n
        lines.append((a + n * d, t))
    out = []
    for k in range(4):
        (p1, t1), (p2, t2) = lines[k - 1], lines[k]
        A = np.array([t1, -t2]).T
        try:
            u = np.linalg.solve(A, p2 - p1)
            out.append(p1 + u[0] * t1)
        except np.linalg.LinAlgError:
            out.append(q[k])
    return np.asarray(out)


def mask_markers(img: np.ndarray, s: Sample) -> np.ndarray:
    """Cropped-marker path: paint the ring with the surround colour measured just outside it, and
    repaint the blur-wide rim just inside the content edge (lit by the white ring through optical
    blur) with each side's own content colour, so no artificial edge marks the true quad.
    Feathered with the edge blur measured on the ring's outer edge."""
    gt = (s.capture or {}).get("gt") or {}
    if not gt.get("ring_quad"):
        return img
    ring = np.asarray(gt["ring_quad"], np.float64)
    content = np.asarray(gt["content_edge_quad"], np.float64)
    h, w = img.shape[:2]
    c = ring.mean(0)
    band = _poly_mask((h, w), c + (ring - c) * 1.06)
    band[_poly_mask((h, w), ring) > 0] = 0
    colour = np.median(img[band > 0], axis=0) if (band > 0).sum() > 50 else np.zeros(3)
    sigma = edge_sigma(img, ring) or 0.8
    d = float(np.ceil(2.5 * sigma + 1.0))
    paint = np.zeros((h, w, 3), np.float32)
    alpha = np.zeros((h, w), np.float32)
    ring_m = _poly_mask((h, w), ring).astype(np.float32) / 255.0
    ring_m[_poly_mask((h, w), content) > 0] = 0.0
    paint[ring_m > 0] = colour
    alpha = np.maximum(alpha, ring_m)
    inner, inner2 = _inset(content, d), _inset(content, 2 * d + 1)
    for k in range(4):
        rim = np.array([content[k], content[(k + 1) % 4], inner[(k + 1) % 4], inner[k]])
        smp = np.array([inner[k], inner[(k + 1) % 4], inner2[(k + 1) % 4], inner2[k]])
        sm = _poly_mask((h, w), smp) > 0
        if sm.sum() < 10:
            continue
        rm = _poly_mask((h, w), rim) > 0
        paint[rm] = np.median(img[sm], axis=0)
        alpha[rm] = 1.0
    a = cv2.GaussianBlur(alpha, (0, 0), max(0.3, sigma))[:, :, None]
    out = img.astype(np.float32) * (1 - a) + paint * a
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- helpers
def _display_key(s: Sample) -> str:
    """Bootstrap cluster = one slide's content within one capture: all frames of a display, every
    cycle of a repeated slide and every retake of a photo share it (their outcomes are correlated)."""
    cap = s.capture or {}
    return f"{cap.get('capture_uid', s.session_id)}#{(cap.get('slide') or {}).get('code', s.sample_id)}"


def _augment(rows: list[dict[str, Any]], by_id: dict[str, Sample]) -> list[dict[str, Any]]:
    for r in rows:
        s = by_id[r["sample_id"]]
        cap = s.capture or {}
        r["display"] = _display_key(s)
        r["capture_session"] = cap.get("capture_session")
        r["block"] = (cap.get("slide") or {}).get("block")
        r["slide_kind"] = (cap.get("slide") or {}).get("kind")
        r["assignment"] = (cap.get("gt") or {}).get("assignment")
    return rows


def _record_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    per: dict[str, dict[str, Any]] = {}
    for r in rows:
        x = per.setdefault(r["sample_id"], {"sample_id": r["sample_id"], "display": r["display"],
                                            "session_id": r["session_id"], "ok": True})
        x["ok"] = x["ok"] and (r["correct"] if r["readable"] else not r["accepted"])
    return list(per.values())


def _detection_counts(samples: list[Sample], records: list[Any], iou_ok: float = 0.95) -> dict[str, Any]:
    n = missed = incorrect = 0
    for s, r in zip(samples, records):
        if s.quad is None or r.screen is None or r.screen.method in ("oracle", "fixed", "rectified"):
            continue
        n += 1
        if r.screen.quad is None:
            missed += 1
        elif quad_iou(r.screen.quad, s.quad) < iou_ok:
            incorrect += 1
    return {"n": n, "missed": missed, "incorrect_iou_lt_0.95": incorrect,
            "missed_rate": round(missed / n, 4) if n else None,
            "incorrect_rate": round(incorrect / n, 4) if n else None}


def _with_labels(s: Sample, values: dict[str, str] | None) -> Sample:
    if not values:
        return s
    d = s.to_dict()
    d["labels"] = {k: values.get(k, v) for k, v in s.labels.items()}
    return Sample.from_dict(d)


def _subset(samples: list[Sample], mode: str) -> list[Sample]:
    kind = lambda s: ((s.capture or {}).get("slide") or {}).get("kind")
    gt = lambda s: (s.capture or {}).get("gt") or {}
    if mode == "oracle":
        return [s for s in samples if kind(s) == "marker" and s.screen_quad is not None]
    if mode == "detect":
        return [s for s in samples if kind(s) == "marker"]
    if mode == "detect_masked":   # the ring must be located by this frame's own markers
        return [s for s in samples if kind(s) == "marker" and gt(s).get("ring_quad") and gt(s).get("quad_source") == "markers"]
    if mode in ("twin_detect", "twin_oracle"):
        return [s for s in samples if kind(s) == "twin"]
    if mode == "clean":
        return [s for s in samples if kind(s) == "marker" and (s.capture or {}).get("clean_image")]
    raise ValueError(mode)


def _cfg_for(cfg: PipelineConfig, mode: str) -> tuple[PipelineConfig, str, Any]:
    if mode in ("oracle", "twin_oracle"):
        return cfg.with_overrides(screen_mode="oracle", name=f"{cfg.name}@oracle"), "camera", None
    if mode in ("detect", "twin_detect"):
        return cfg.with_overrides(screen_mode="detect", name=f"{cfg.name}@detect"), "camera", None
    if mode == "detect_masked":
        return cfg.with_overrides(screen_mode="detect", name=f"{cfg.name}@detect_masked"), "camera", mask_markers
    if mode == "clean":
        return cfg.with_overrides(name=f"{cfg.name}@clean"), "clean", None
    raise ValueError(mode)


def _brief(m: dict[str, Any]) -> dict[str, Any]:
    out = {k: m.get(k) for k in HEADLINE}
    out["records"] = m.get("records")
    out["latency_ms"] = {k: m["latency_ms"].get(k) for k in ("end_to_end", "screen", "recognize") if k in m["latency_ms"]}
    out["field_latency_ms"] = m.get("field_latency_ms")
    out["calibration"] = {"ece": m["calibration"]["ece"], "brier": m["calibration"]["brier"],
                          "reliability": m["calibration"]["bins"],
                          "ece_raw": m["calibration_raw"]["ece"]}
    out["resources"] = {k: m["resources"].get(k) for k in ("peak_rss_mb_incl_children", "cpu_s", "wall_s",
                                                            "cpu_util_cores", "cpu_util_pct_of_machine", "gpu_util")}
    if "screen_detection" in m:
        out["screen_detection"] = m["screen_detection"]
    return out


# ----------------------------------------------------------------------------- replay scoring
class _FrameTruth:
    """Ground truth for any video frame from the ingest alignment + per-frame marker geometry."""

    def __init__(self, ds: Dataset, deck: dict[str, Any] | None, vid_rep: dict[str, Any], holdout: Any,
                 session: str, guard_s: float, allow_test: bool):
        self.ok = deck is not None
        self.deck, self.ds, self.holdout, self.session = deck, ds, holdout, session
        self.guard_s, self.allow_test = guard_s, allow_test
        self.al: list[Alignment] = []
        for bname, b in (vid_rep.get("blocks") or {}).items():
            if "alignment" not in b or "schedule" not in b or b.get("error"):
                continue
            sc = b["schedule"]
            sched = BlockSchedule(bname, sc["items"], int(sc["steps"]), float(sc["interval_s"]), sc.get("page_times"))
            a = b["alignment"]
            self.al.append(Alignment(bname, a["c_s"], a["rate"], a["method"], a["n_obs"], a["n_assigned"],
                                     a["n_boundaries"], a["resid_s"], a["agreement"], schedule=sched))
        idx_path = ds.root / vid_rep.get("frame_index", "")
        self.geo: dict[int, tuple[float, int, np.ndarray]] = {}
        self.size = None
        if vid_rep.get("frame_index") and idx_path.exists():
            z = np.load(idx_path)
            for i, t, c, H in zip(z["index"], z["t"], z["code"], z["H"]):
                self.geo[int(i)] = (float(t), int(c), H.reshape(3, 3))
            self.size = (int(z["width"]), int(z["height"]))
        self._times = np.array(sorted((v[0], k) for k, v in self.geo.items()) or np.zeros((0, 2)))
        self.frame_times = None
        if vid_rep.get("frame_index") and idx_path.exists():
            z = np.load(idx_path)
            if "times" in z.files:
                self.frame_times = z["times"]

    def time_of(self, i: int, t: float) -> float:
        """The ingest time base (alignment was fitted on it), looked up by frame index."""
        if self.frame_times is not None and 0 <= i < len(self.frame_times):
            return float(self.frame_times[i])
        return t

    def locate(self, t: float) -> tuple[Alignment | None, int | None, float | None]:
        for a in self.al:
            j, ph = a.locate(t)
            if j is not None:
                return a, j, ph
        return None, None, None

    def geometry(self, i: int, t: float, code: int) -> np.ndarray | None:
        """Slide->image homography for frame i: its own markers, else a decoded frame of the same
        slide within 0.5 s (handheld motion makes older geometry wrong)."""
        if i in self.geo and self.geo[i][1] == code:
            return self.geo[i][2]
        if not len(self._times):
            return None
        k = int(np.searchsorted(self._times[:, 0], t))
        best = None
        for kk in range(max(0, k - 3), min(len(self._times), k + 3)):
            tt, ii = self._times[kk]
            t0, cc, HH = self.geo[int(ii)]
            if cc == code and abs(t0 - t) <= 0.5 and (best is None or abs(t0 - t) < best[0]):
                best = (abs(t0 - t), HH)
        return None if best is None else best[1]

    def slide_at(self, t: float) -> dict[str, Any] | None:
        a, j, _ = self.locate(t)
        if a is None or not self.ok:
            return None
        return self.deck["_by_code"][a.schedule.code_at(j)]

    def layout_for(self, t: float) -> Any:
        a, j, _ = self.locate(t)
        if a is None:
            a = self.al[0] if self.al else None
            j = 0
        if a is None or not self.ok:
            return None
        slide = self.deck["_by_code"][a.schedule.code_at(j)]
        return self.ds.layouts[slide["layout_id"]]

    def score(self, i: int, t: float, rec: Any) -> tuple[int, int] | None:
        if not self.ok or rec is None or not hasattr(rec, "fields"):
            return None
        t = self.time_of(i, t)
        a, j, ph = self.locate(t)
        if a is None:
            return None
        g = self.guard_s / max(a.schedule.length(j) * a.r, 1e-6)
        if not g <= ph <= 1 - g:
            return None
        slide = self.deck["_by_code"][a.schedule.code_at(j)]
        if not self.allow_test and self.holdout.is_heldout(self.session, slide["family"]):
            return None                    # sealed content is never scored during development
        H = self.geometry(i, t, slide["code"])
        if H is None or self.size is None:
            return None
        geom = self.deck["_geom"][slide["family"]]
        labels = {}
        for name, value in slide["values"].items():
            poly = project(H, geom.content_box_to_slide(tuple(slide["ink_boxes"][name])))
            labels[name] = value if polygon_visible_fraction(poly, self.size) >= 0.98 else None
        s = Sample(f"replay#{i}", slide["layout_id"], "replay", slide["family"], "synthetic", labels)
        rows = field_rows(s, rec, self.ds.layouts[slide["layout_id"]])
        readable = [r for r in rows if r["readable"]]
        return len(readable), sum(r["correct"] for r in readable)


# ----------------------------------------------------------------------------- main
def evaluate_dataset(dataset_dir: str | Path, configs: list[str | Path], report_dir: str | Path,
                     runs_root: str | Path = "runs", allow_test: bool = False, modes: list[str] | None = None,
                     replay_clock: str = "wall", window_s: float = 600.0, max_replay_frames: int | None = None,
                     deck_dir: str | Path | None = None, n_boot: int = 1000,
                     replay_screen: str = "oracle") -> dict[str, Any]:
    t_start = time.perf_counter()
    root = Path(dataset_dir)
    ds = Dataset(root)
    splits = json.loads((root / "splits.json").read_text())
    ingest = json.loads((root / "ingest_report.json").read_text())
    holdout = load_holdout()
    seal = (splits.get("holdout") or {}).get("seal_sha256")
    if seal != holdout.seal_sha256:
        raise RuntimeError(f"splits.json was not written under the current seal ({seal} vs {holdout.seal_sha256})")
    by_id = {s.sample_id: s for s in ds.samples}
    sets: dict[str, list[Sample]] = {"dev": ds.split("train") + ds.split("val")}
    sealed = {k: len(splits["splits"].get(k, [])) for k in ("test_id", "test_ood")}
    if allow_test:
        sets["test_id"] = ds.split("test_id"); sets["test_ood"] = ds.split("test_ood")
    for k in list(sets):
        sets[k] = sorted(sets[k], key=lambda s: s.sample_id)
    modes = list(modes or MODES)
    simulated = bool(ingest.get("simulated"))
    source = sorted({s.source for s in ds.samples})
    deck = None
    from .deck import load_deck
    for cand in (deck_dir, (ingest.get("deck") or {}).get("dir")):
        if cand and (Path(cand) / "deck.json").exists():
            deck = load_deck(cand)
            break

    summary: dict[str, Any] = {
        "format": "visrec-physical-summary/1", "uid": ingest.get("uid"), "session": ingest.get("session"),
        "kind": ingest.get("kind"), "label": "SYNTHETIC (simulated capture, not physical evidence)" if simulated
        else ("PHYSICAL CAMERA" if "camera" in source else "SCREEN CAPTURE (clean digital baseline)"),
        "simulated": simulated, "sources": source, "dataset": str(root),
        "manifest_sha256": ds.manifest_sha256(), "splits_sha256": file_sha256(root / "splits.json"),
        "seal_sha256": holdout.seal_sha256, "allow_test": allow_test,
        "environment": environment_info(), "ingest": _ingest_brief(ingest),
        "splits": {k: len(v) for k, v in splits["splits"].items()},
        "sealed_not_evaluated": None if allow_test else sealed,
        "configs": {}, "replay": {}, "notes": [],
    }
    if not allow_test and any(sealed.values()):
        summary["notes"].append(f"held-out data sealed: {sealed} samples were ingested and QC-checked but not "
                                "evaluated (run with --allow-test only for the owner's acceptance run)")
    engines_ok = []
    for cpath in configs:
        base = PipelineConfig.load(cpath)
        e = dict(base.engine)
        try:
            engine = create_engine(e.pop("name"), **e.get("params", {}))
        except EngineUnavailable as ex:
            summary["configs"][base.name] = {"status": f"engine unavailable: {ex}"}
            continue
        engines_ok.append((base, engine))
        creport: dict[str, Any] = {"config": str(cpath), "fingerprint": base.fingerprint(),
                                   "engine_version": engine.version(), "sets": {}}
        for set_name, samples in sets.items():
            if not samples:
                continue
            sreport: dict[str, Any] = {}
            for mode in modes:
                sub = _subset(samples, mode)
                if not sub:
                    continue
                cfg, input_mode, transform = _cfg_for(base, mode)
                if mode == "clean":   # the pristine render shows every field, even if the photo cut it off
                    sub = [_with_labels(s, (s.capture.get("slide") or {}).get("values")) for s in sub]
                res = run_eval(ds, set_name, cfg, input_mode, samples=sub, engine=engine, transform=transform)
                rows = _augment(res["rows"], by_id)
                m = res["metrics"]
                run = Run(runs_root, f"physical_{ingest.get('uid')}_{base.name}_{set_name}_{mode}")
                run.log_config(cfg.to_dict())
                run.meta.update({"dataset": str(root), "manifest_sha256": summary["manifest_sha256"],
                                 "splits_sha256": summary["splits_sha256"], "split": set_name, "mode": mode,
                                 "input_mode": input_mode, "physical_session": ingest.get("uid"),
                                 "simulated": simulated, "config_fingerprint": cfg.fingerprint(),
                                 "engine_version": m["engine_version"], "environment": summary["environment"],
                                 "samples": len(sub)})
                run.log_json("metrics.json", m)
                run.log_rows("field_rows.jsonl", rows)
                run.log_rows("records.jsonl", [r.to_dict() for r in res["records"]])
                b = _brief(m)
                b["samples"] = len(sub)
                b["ci"] = {
                    "field_accuracy_by_display": cluster_bootstrap_ci([r for r in rows if r["readable"]], "correct",
                                                                      "display", n_boot),
                    "field_accuracy_by_session_family": cluster_bootstrap_ci([r for r in rows if r["readable"]],
                                                                             "correct", "session_id", n_boot),
                    "record_accuracy_by_display": cluster_bootstrap_ci(_record_rows(rows), "ok", "display", n_boot),
                }
                if mode not in ("oracle", "twin_oracle", "clean"):
                    b["detection_counts"] = _detection_counts(sub, res["records"])
                b["by_condition"] = {k: v for k, v in m.get("by_tag", {}).items()
                                     if k.startswith(("block_", "dist_", "angle_", "light_", "support_", "motion_"))}
                b["by_text_px"] = m.get("by_text_px")
                run.finish({k: b.get(k) for k in ("field_accuracy", "record_accuracy", "confident_incorrect_rate")}
                           | {"mode": mode, "split": set_name})
                b["run"] = str(run.dir)
                if mode == "oracle" and set_name == "dev":
                    comp = estimate_components(rows)
                    b["variance_components"] = comp
                sreport[mode] = b
            creport["sets"][set_name] = sreport
        summary["configs"][base.name] = creport
    # re-plan with what this session measured (oracle, dev)
    first = next((c for c in summary["configs"].values() if "sets" in c and "dev" in c["sets"]
                  and "oracle" in c["sets"]["dev"]), None)
    if first is not None:
        comp = first["sets"]["dev"]["oracle"].get("variance_components") or {}
        acc = first["sets"]["dev"]["oracle"].get("field_accuracy")
        if acc is not None and comp.get("rho_field") is not None:
            from .deck import KitConfig
            try:
                kit = KitConfig.load()
                p = float(min(max(acc, 0.5), 0.995))
                rp = plan_kit(kit, holdout, p=p, rho_field=comp["rho_field"],
                              rho_frame=comp["rho_frame"] if comp.get("rho_frame") is not None else 0.6)
                summary["replan"] = {"inputs": {"p": round(p, 4), "rho_field": comp["rho_field"],
                                                "rho_frame": comp.get("rho_frame"),
                                                "rho_frame_source": "measured" if comp.get("rho_frame") is not None else "assumed 0.6"},
                                     "sessions": rp["sessions"], "required_neff": rp["required_neff"]}
            except Exception as ex:  # planning is advisory; never fail the session report on it
                summary["notes"].append(f"re-plan skipped: {ex}")
    # real-time replay + stability (videos)
    if replay_clock != "off" and engines_ok:
        base, engine = engines_ok[0]
        summary["replay"] = _replay_videos(ds, ingest, deck, holdout, base, engine, replay_clock, window_s,
                                           max_replay_frames, allow_test, sets, replay_screen)
    summary["wall_s"] = round(time.perf_counter() - t_start, 1)
    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (out / "summary.md").write_text(summary_markdown(summary))
    return summary


def _replay_videos(ds: Dataset, ingest: dict[str, Any], deck: dict[str, Any] | None, holdout: Any,
                   base: PipelineConfig, engine: Any, clock: str, window_s: float, max_frames: int | None,
                   allow_test: bool, sets: dict[str, list[Sample]], screen: str = "oracle") -> dict[str, Any]:
    out: dict[str, Any] = {}
    session = ingest.get("session")
    allowed_videos = {s.video for v in sets.values() for s in v if s.video}
    guard = float(deck["timing"]["guard_s"]) if deck else 0.25
    cfg = base.with_overrides(screen_mode=screen, name=f"{base.name}@replay_{screen}")
    pipe = RecognitionPipeline(cfg, engine=engine)
    pipe_detect = RecognitionPipeline(base.with_overrides(screen_mode="detect"), engine=engine)
    for name, vr in (ingest.get("videos") or {}).items():
        rel = vr.get("file")
        if not rel or vr.get("error"):
            continue
        if session in holdout.test_sessions and not allow_test:
            out[name] = {"status": "sealed (held-out session): not replayed"}
            continue
        if rel not in allowed_videos:
            out[name] = {"status": "no development frames from this video: not replayed"}
            continue
        if deck is None:
            out[name] = {"status": "deck not found (pass --deck): replay needs its layouts and schedule"}
            continue
        truth = _FrameTruth(ds, deck, vr, holdout, session, guard, allow_test)
        if not truth.al:
            out[name] = {"status": "no timed block aligned in this video (still-block or screen recording): not replayed"}
            continue
        n_detect = [0, 0]   # frames processed with natural detection / with marker geometry

        def process(img: np.ndarray, i: int, t: float) -> Any:
            tt = truth.time_of(i, t)
            slide = truth.slide_at(tt)
            if slide is not None and not allow_test and holdout.is_heldout(session, slide["family"]):
                return SEALED                     # sealed content is never recognised during development
            lay = truth.layout_for(tt)
            if lay is None:
                raise RuntimeError("no layout for this frame")
            quad = None
            if screen == "oracle" and slide is not None:
                H = truth.geometry(i, tt, slide["code"])
                if H is not None:
                    quad = project(H, truth.deck["_geom"][slide["family"]].content_corners()).astype(np.float32)
            if screen == "oracle" and quad is None:
                n_detect[0] += 1                  # no marker geometry for this frame: natural detection
                return pipe_detect.process(img, lay, f"{name}#{i}")
            n_detect[1] += 1
            return pipe.process(img, lay, f"{name}#{i}", quad)

        res = replay(ds.root / rel, process, clock=clock, max_frames=max_frames)
        scores = {}
        for p in res.processed:
            sc = truth.score(p.index, p.t_video, p.result)
            if sc is not None and sc[0] > 0:
                scores[p.index] = sc
        m = replay_metrics(res, scores, window_s)
        m["config"] = cfg.name
        m["frames_with_marker_geometry"], m["frames_with_natural_detection"] = n_detect[1], n_detect[0]
        m["screen"] = (screen + (" (marker geometry from ingest: measures the recognition stage in real time)"
                                 if screen == "oracle" else " (natural detection; biased by the marker ring)"))
        m["scoring"] = ("dev frames inside the guard band with marker geometry within 0.5 s; "
                        "sealed families are never scored without --allow-test")
        out[name] = m
    return out


def _ingest_brief(r: dict[str, Any]) -> dict[str, Any]:
    keys = ("uid", "samples", "by_kind", "by_assignment", "by_quad_source", "by_split_role", "labels_null",
            "labels_total", "gt_rms_px", "gt_content_ncc", "rejects", "reject_reasons", "photos", "warnings")
    out = {k: r.get(k) for k in keys}
    out["videos"] = {n: {k: v.get(k) for k in ("frames", "fps", "decoded", "error")} | {
        "blocks": {b: {k: x.get(k) for k in ("alignment", "selected", "status", "conflicted_steps", "error", "runs")}
                   for b, x in (v.get("blocks") or {}).items()}} for n, v in (r.get("videos") or {}).items()}
    return out


# ----------------------------------------------------------------------------- markdown
def _pct(x: Any) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def _ci(c: dict[str, Any] | None) -> str:
    if not c or c.get("mean") is None:
        return "—"
    return f"[{100 * c['ci_lo']:.1f}, {100 * c['ci_hi']:.1f}] ({c['n_clusters']} cl.)"


def summary_markdown(s: dict[str, Any]) -> str:
    env = s["environment"]
    L = [f"# Physical session {s['uid']} — {s['label']}", "",
         f"Session `{s['session']}` · seal `{s['seal_sha256'][:12]}` · dataset `{s['dataset']}` · "
         f"manifest `{s['manifest_sha256'][:12]}` · splits `{s['splits_sha256'][:12]}`", "",
         f"Hardware: {env.get('platform')} · {env.get('machine')} · {env.get('cpu_count')} CPUs · "
         f"{env.get('memory_gb')} GB. Every number below comes from the run directories cited per row.", ""]
    if s["simulated"]:
        L += ["> **SYNTHETIC**: these samples come from the camera *simulator* photographing the deck. They test the "
              "harness only and are not physical evidence. Physical validation is pending.", ""]
    for n in s["notes"]:
        L.append(f"- {n}")
    ing = s["ingest"]
    L += ["", "## Ingest (zero manual labelling)", "",
          f"- samples: {ing['samples']} · by kind {ing['by_kind']} · by GT assignment {ing['by_assignment']} · "
          f"quad source {ing['by_quad_source']}",
          f"- split roles: {ing['by_split_role']} · labels null (out of frame) {ing['labels_null']}/{ing['labels_total']}",
          f"- marker fit RMS px {ing['gt_rms_px']} · content NCC {ing['gt_content_ncc']}",
          f"- rejected inputs: {ing['rejects']} {ing['reject_reasons']}"]
    if ing.get("photos"):
        L.append(f"- photos: {ing['photos'].get('files')} files, status {ing['photos'].get('status')}")
    for v, x in (ing.get("videos") or {}).items():
        L.append(f"- video {v}: {x.get('frames')} frames @ {x.get('fps')} fps, {x.get('decoded')} with readable markers"
                 + (f", ERROR {x['error']}" if x.get("error") else ""))
        for b, bb in (x.get("blocks") or {}).items():
            al = bb.get("alignment") or {}
            L.append(f"  - block {b}: alignment {al.get('method')} agreement {al.get('agreement')} "
                     f"resid {al.get('resid_s')} s; selected {bb.get('selected')} {bb.get('status') or ''}"
                     + (f" ERROR {bb['error']}" if bb.get("error") else ""))
    for w in ing.get("warnings") or []:
        L.append(f"- warning: {w}")
    L += ["", f"Splits: {s['splits']}" + (f" · sealed, not evaluated: {s['sealed_not_evaluated']}"
                                         if s.get("sealed_not_evaluated") else ""), ""]
    for cname, c in s["configs"].items():
        L += [f"## {cname}", ""]
        if "sets" not in c:
            L += [f"{c.get('status')}", ""]
            continue
        L.append(f"Engine {c['engine_version']} · config fingerprint `{c['fingerprint']}`")
        for set_name, modes in c["sets"].items():
            L += ["", f"### {set_name}", "",
                  "| mode | samples | field acc | 95% CI (displays) | 95% CI (session×family) | record acc | CER | "
                  "confident-incorrect | missing | coverage | ECE | p50/p95/p99 ms | peak RSS MB | run |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for mode, b in modes.items():
                lat = (b.get("latency_ms") or {}).get("end_to_end") or {}
                L.append(f"| {mode} | {b['samples']} | {_pct(b['field_accuracy'])} | "
                         f"{_ci(b['ci']['field_accuracy_by_display'])} | {_ci(b['ci']['field_accuracy_by_session_family'])} | "
                         f"{_pct(b['record_accuracy'])} | {b['mean_cer']} | {_pct(b['confident_incorrect_rate'])} "
                         f"({b['confident_incorrect_count']}) | {_pct(b['missing_rate'])} | {_pct(b['coverage'])} | "
                         f"{b['calibration']['ece']} | {lat.get('p50')}/{lat.get('p95')}/{lat.get('p99')} | "
                         f"{b['resources'].get('peak_rss_mb_incl_children')} | `{Path(b['run']).name}` |")
            det = [(m, b) for m, b in modes.items() if b.get("screen_detection") or b.get("detection_counts")]
            if det:
                L += ["", "Screen detection (natural; `detect` is biased by the marker ring, `twin_detect` is the "
                      "marker-free reference, `detect_masked` the approximate cropped-marker path):", "",
                      "| mode | n | found | missed | incorrect (IoU<0.95) | IoU mean | corner err (median) |",
                      "|---|---|---|---|---|---|---|"]
                for m, b in det:
                    sd, dc = b.get("screen_detection") or {}, b.get("detection_counts") or {}
                    L.append(f"| {m} | {dc.get('n')} | {_pct(sd.get('found_rate'))} | {dc.get('missed')} | "
                             f"{dc.get('incorrect_iou_lt_0.95')} | {sd.get('iou_mean')} | {sd.get('corner_err_median')} |")
            orc = modes.get("oracle") or {}
            if orc.get("by_condition"):
                L += ["", "Oracle field accuracy by condition (tags):", "", "| condition | readable fields | field acc | "
                      "confident-incorrect |", "|---|---|---|---|"]
                for k, v in sorted(orc["by_condition"].items()):
                    L.append(f"| {k} | {v['fields_readable']} | {_pct(v['field_accuracy'])} | {_pct(v['confident_incorrect_rate'])} |")
            if orc.get("calibration", {}).get("reliability"):
                L += ["", "Reliability (oracle, calibrated confidence vs raw correctness): "
                      + ", ".join(f"[{x['lo']:.1f},{x['hi']:.1f}) n={x['n']} conf {x['mean_conf']} acc {x['accuracy']}"
                                  for x in orc["calibration"]["reliability"])]
            if orc.get("variance_components"):
                L += ["", f"Variance components (measured, oracle dev): {orc['variance_components']}"]
        L.append("")
    if s.get("replan"):
        L += ["## Re-planned data volume (inputs measured above)", "", f"Inputs: {s['replan']['inputs']}", "",
              "| session | part | photos | video displays | n_eff | ± at p | ± at p=0.5 |", "|---|---|---|---|---|---|---|"]
        for sess, parts in s["replan"]["sessions"].items():
            for role, v in parts.items():
                L.append(f"| {sess} | {role} | {v['photos']} | {v['video_displays']} | {v['neff']} | "
                         f"{v['half_width_at_p']:.1%} | {v['half_width_worst']:.1%} |")
        L.append("")
    if s.get("replay"):
        L += ["## Real-time replay and stability (prerecorded video; drop policy: skip to latest)", ""]
        for v, m in s["replay"].items():
            if "status" in m:
                L.append(f"- {v}: {m['status']}")
                continue
            st = m["stability"]
            L += [f"### {v} ({m['clock']} clock, config {m['config']}; screen {m['screen']})", "",
                  f"- frames: {m['frames_total']} at {m['fps_native']} fps · processed {m['frames_processed']} · "
                  f"dropped {m['frames_dropped']} ({_pct(m['drop_rate'])}) · processed fps {m['processed_fps']}",
                  f"- latency ms {m['latency_ms']} · staleness ms p95 {m['staleness_ms']['p95']} · "
                  f"end-to-end ms p95 {m['end_to_end_ms']['p95']}",
                  f"- field accuracy on processed, scored frames: {_pct(m['field_accuracy_processed'])} "
                  f"({m['scored_frames']} frames)",
                  f"- exceptions {m['exceptions']} {m['exception_examples']} · crashed {bool(m['crashed'])}",
                  f"- drift: latency {st['latency_ms_slope_per_10min']} ms/10 min (per field "
                  f"{st['latency_per_field_ms_slope_per_10min']}), RSS {st['rss_mb_slope_per_10min']} MB/10 min, "
                  f"error rate {st['error_rate_slope_per_10min']} /10 min",
                  f"- camera connection stability: {m['camera_connection_stability']}", "",
                  f"| window | t (s) | processed | latency p50/p95/p99 ms | error rate | exceptions | RSS mean/max MB |",
                  "|---|---|---|---|---|---|---|"]
            for w in m["windows"]:
                l = w["latency_ms"]
                L.append(f"| {w['window']} | {w['t_from_s']:.0f}–{w['t_to_s']:.0f} | {w['frames_processed']} | "
                         f"{l['p50']}/{l['p95']}/{l['p99']} | {_pct(w['error_rate'])} | {w['exceptions']} | "
                         f"{w['rss_mb_mean']}/{w['rss_mb_max']} |")
            L.append("")
    L += ["", "Thresholds for acceptance are set by the owner (ROADMAP.md, physical track); this report makes "
          "no pass/fail judgement.", ""]
    return "\n".join(L)
