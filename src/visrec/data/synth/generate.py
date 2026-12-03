"""Generate a synthetic camera-capture dataset in the standard manifest format.

Structure mirrors real data collection: interface *families* contain recording
*sessions* (fixed device, lens, lighting and base pose) which contain *frames*
(handheld pose jitter, per-frame blur, changing values, occasional occlusion).
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ...io.images import save_image
from ...layout import save_layout
from ..manifest import Sample, write_manifest
from .camera import CaptureParams, capture
from .render import find_fonts, make_family, render


def _u(rng: np.random.Generator, r: list[float] | tuple[float, float]) -> float:
    return float(rng.uniform(r[0], r[1]))


def sample_session_params(cam: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    sizes = cam["out_sizes"]
    s: dict[str, Any] = {
        "out_size": tuple(sizes[rng.integers(len(sizes))]),
        "yaw": _u(rng, cam["yaw"]), "pitch": _u(rng, cam["pitch"]), "roll": _u(rng, cam["roll"]),
        "screen_frac": _u(rng, cam["screen_frac"]),
        "offset": (_u(rng, cam["offset"]), _u(rng, cam["offset"])),
        "lens_k1": _u(rng, cam["lens_k1"]),
        "gain": _u(rng, cam["gain"]), "gamma": _u(rng, cam["gamma"]),
        "wb": tuple(_u(rng, cam["wb"]) for _ in range(3)),
        "noise_sigma": _u(rng, cam["noise_sigma"]),
        "jpeg_quality": int(_u(rng, cam["jpeg_quality"])),
        "moire": _u(rng, cam["moire"]["strength"]) if rng.random() < cam["moire"]["p"] else 0.0,
        "bezel_color": tuple(int(x) for x in rng.integers(5, 60, 3)),
        "glare": [],
    }
    if rng.random() < cam["glare"]["p"]:
        for _ in range(int(rng.integers(cam["glare"]["n"][0], cam["glare"]["n"][1] + 1))):
            s["glare"].append({"u": float(rng.uniform(0.1, 0.9)), "v": float(rng.uniform(0.1, 0.9)),
                               "sigma": _u(rng, cam["glare"]["sigma"]),
                               "intensity": _u(rng, cam["glare"]["intensity"])})
    return s


def sample_frame_params(base: dict[str, Any], cam: dict[str, Any], rng: np.random.Generator) -> CaptureParams:
    j = cam["frame_jitter"]
    p = dict(base)
    p["yaw"] += rng.normal(0, j["yaw"]); p["pitch"] += rng.normal(0, j["pitch"]); p["roll"] += rng.normal(0, j["roll"])
    p["screen_frac"] = float(np.clip(p["screen_frac"] + rng.normal(0, j["screen_frac"]), 0.2, 1.1))
    p["offset"] = (p["offset"][0] + rng.normal(0, j["offset"]), p["offset"][1] + rng.normal(0, j["offset"]))
    if rng.random() < cam["motion"]["p"]:
        p["motion_len"] = _u(rng, cam["motion"]["length"]); p["motion_angle"] = float(rng.uniform(0, 180))
    if rng.random() < cam["defocus"]["p"]:
        p["defocus"] = _u(rng, cam["defocus"]["radius"])
    if rng.random() < cam["occlusion"]["p"]:
        p["occluder"] = {"u": float(rng.uniform(0.1, 0.9)), "v": float(rng.uniform(0.2, 1.0)),
                         "rx": float(rng.uniform(0.03, 0.08)), "ry": float(rng.uniform(0.08, 0.25)),
                         "angle": float(rng.uniform(-40, 40)),
                         "color": [float(x) for x in rng.choice([[90, 120, 170], [60, 80, 120], [30, 30, 30]])]}
    for k in ("yaw", "pitch", "roll"):
        p[k] = float(p[k])
    return CaptureParams(**p)


def generate(cfg: dict[str, Any], out: str | Path) -> dict[str, Any]:
    out = Path(out)
    if (out / "manifest.jsonl").exists():
        raise FileExistsError(f"{out} already contains a dataset")
    rng = np.random.default_rng(cfg["seed"])
    font_dirs = cfg.get("font_dirs") or None  # optional: search only these dirs (portable datasets)
    fonts = find_fonts(cfg["fonts"], font_dirs) if cfg.get("fonts") else find_fonts(font_dirs=font_dirs)
    if font_dirs and not fonts:
        raise RuntimeError(f"no candidate fonts found in font_dirs={font_dirs}")
    cam = cfg["camera"]
    vis_thr = cfg.get("visibility_threshold", 0.98)
    samples: list[Sample] = []
    fam_desc = []
    for fi in range(cfg["n_families"]):
        fam_id = f"fam{fi:02d}"
        fam_rng = np.random.default_rng([cfg["seed"], fi])
        fam = make_family(fam_id, fam_rng, fonts, tuple(cfg.get("font_px_range", (16, 44))))
        save_layout(fam.layout(), out / "layouts" / f"{fam_id}.yaml")
        fam_desc.append(fam.describe())
        for si in range(cfg["sessions_per_family"]):
            sess_id = f"{fam_id}_s{si:02d}"
            srng = np.random.default_rng([cfg["seed"], fi, si])
            base = sample_session_params(cam, srng)
            for k in range(cfg["frames_per_session"]):
                frng = np.random.default_rng([cfg["seed"], fi, si, k])
                rs = render(fam, frng)
                params = sample_frame_params(base, cam, frng)
                cap = capture(rs.image, rs.ink_boxes, params, frng)
                sid = f"{sess_id}_f{k:03d}"
                rel = f"images/{fam_id}/{sess_id}/{sid}.jpg"
                save_image(out / rel, cap.image, jpeg_quality=params.jpeg_quality)
                labels = {n: (v if cap.visible_frac[n] >= vis_thr else None) for n, v in rs.values.items()}
                capture_meta: dict[str, Any] = {
                    "device": f"synthcam_{sess_id}", "params": params.to_dict(),
                    "visible_frac": {k2: round(v, 4) for k2, v in cap.visible_frac.items()},
                    "text_px": {k2: round(v, 2) for k2, v in cap.text_px.items()},
                    "ground_truth_values": rs.values,
                    "ink_boxes_norm": {n: [round(b[0] / fam.canvas[0], 5), round(b[1] / fam.canvas[1], 5),
                                           round(b[2] / fam.canvas[0], 5), round(b[3] / fam.canvas[1], 5)]
                                       for n, b in rs.ink_boxes.items()},
                }
                if cfg.get("write_clean", True):
                    crel = f"clean/{fam_id}/{sess_id}/{sid}.png"
                    save_image(out / crel, rs.image)
                    capture_meta["clean_image"] = crel
                samples.append(Sample(
                    sample_id=sid, image=rel, layout_id=fam_id, session_id=sess_id, interface_family=fam_id,
                    source="synthetic", labels=labels, screen_quad=np.round(cap.quad, 2).tolist(),
                    capture=capture_meta, tags=_tags(params, cap),
                ))
    write_manifest(samples, out / "manifest.jsonl")
    (out / "families.json").write_text(json.dumps(fam_desc, indent=1))
    (out / "generation_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return {"samples": len(samples), "families": cfg["n_families"], "fonts": sorted(fonts)}


def _tags(p: CaptureParams, cap: Any) -> list[str]:
    t = []
    if p.moire > 0: t.append("moire")
    if p.glare: t.append("glare")
    if p.motion_len >= 3: t.append("motion_blur")
    if p.defocus >= 1: t.append("defocus")
    if p.occluder: t.append("occlusion")
    if abs(p.yaw) > 20 or abs(p.pitch) > 15: t.append("oblique")
    if abs(p.lens_k1) > 0.06: t.append("lens_distortion")
    if p.jpeg_quality < 60: t.append("heavy_jpeg")
    if p.gain < 0.8 or p.gain > 1.3: t.append("exposure")
    if min(cap.text_px.values()) < 12: t.append("small_text")
    return t
