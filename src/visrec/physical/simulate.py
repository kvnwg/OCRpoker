"""Virtual photographer: "photographs" and "films" a deck with the synthetic camera simulator.

Produces a session folder in exactly the owner-facing format (session.yaml, photos/, videos/,
optional playback log), with ``simulated: true`` so ingest labels every sample ``synthetic``
(never ``camera``). Ground truth from the simulator itself goes to ``_truth/`` (ignored by
ingest) so tests can check what ingest recovered from the markers alone.

This is a SIMULATION for testing the harness end to end. It says nothing about real cameras.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

from ..data.synth.camera import CaptureParams, _background, capture
from ..io.images import load_image
from .deck import load_deck

DIST_FRAC = {"near": 0.88, "mid": 0.62, "far": 0.36, "varied": 0.6}
ANGLE_YAW = {"frontal": 0.0, "oblique": 30.0, "steep": 50.0, "varied": 0.0}
HFOV = 62.0


def _f35(out_size: tuple[int, int], hfov: float = HFOV) -> float:
    W, H = out_size
    f = (W / 2) / math.tan(math.radians(hfov) / 2)
    return round(f * 43.2666 / math.hypot(W, H), 2)


def _base_params(nominal: dict[str, str], out_size: tuple[int, int], rng: np.random.Generator) -> CaptureParams:
    yaw = ANGLE_YAW.get(nominal.get("angle", "frontal"), 0.0) * (1 if rng.random() < 0.5 else -1)
    p = CaptureParams(out_size=out_size, yaw=yaw + float(rng.normal(0, 2)), pitch=float(rng.normal(0, 3)),
                      roll=float(rng.normal(0, 1.5)), screen_frac=DIST_FRAC.get(nominal.get("distance", "mid"), 0.6),
                      offset=(float(rng.normal(0, 0.02)), float(rng.normal(0, 0.02))), hfov_deg=HFOV,
                      noise_sigma=2.0, jpeg_quality=92, bezel_color=(20, 20, 22))
    light = nominal.get("lighting", "room_on")
    if light == "dark":
        p.gain, p.noise_sigma = 0.75, 5.0
    elif light == "glare":
        p.glare = [{"u": float(rng.uniform(0.25, 0.75)), "v": float(rng.uniform(0.25, 0.6)), "sigma": 0.12,
                    "intensity": 0.55}]
    return p


def _jitter(p: CaptureParams, rng: np.random.Generator, deg: float, frac: float) -> CaptureParams:
    q = CaptureParams(**{**p.__dict__, "glare": list(p.glare)})
    q.yaw += float(rng.normal(0, deg)); q.pitch += float(rng.normal(0, deg)); q.roll += float(rng.normal(0, deg / 2))
    q.screen_frac = float(np.clip(q.screen_frac + rng.normal(0, frac), 0.25, 0.95))
    return q


def _homography(slide_size: tuple[int, int], quad: np.ndarray) -> np.ndarray:
    W, H = slide_size
    src = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    return cv2.getPerspectiveTransform(src, np.asarray(quad, np.float32)).astype(np.float64)


def _save_jpeg(path: Path, img: np.ndarray, quality: int, when: dt.datetime, f35: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ex = Image.Exif()
    ex[271] = "visrec"
    ex[272] = "visrec-sim camera (SIMULATED)"
    sub = ex.get_ifd(0x8769)
    sub[36867] = when.strftime("%Y:%m:%d %H:%M:%S")
    sub[37521] = f"{when.microsecond // 1000:03d}"
    sub[41989] = int(round(f35))
    Image.fromarray(img[:, :, ::-1]).save(path, "JPEG", quality=int(quality), exif=ex)


def simulate_session(deck_dir: str | Path, out: str | Path, seed: int = 0, capture_date: str | None = None,
                     photo_size: tuple[int, int] = (1600, 1200), video_size: tuple[int, int] = (960, 540),
                     fps: float = 10.0, lead_s: float = 1.33, clock_rate: float = 1.0, tear: bool = True,
                     write_log: bool = True, extra_shots: bool = True, screenshots: int = 0) -> dict[str, Any]:
    deck = load_deck(deck_dir)
    out = Path(out)
    (out / "photos").mkdir(parents=True, exist_ok=True)
    (out / "_truth").mkdir(exist_ok=True)
    date = capture_date or dt.date.today().isoformat()
    when = dt.datetime.fromisoformat(f"{date}T10:00:00")
    rng = np.random.default_rng([seed, deck["deck_no"]])
    slides = {s["code"]: s for s in deck["slides"]}
    images: dict[int, np.ndarray] = {}

    def slide_img(code: int) -> np.ndarray:
        if code not in images:
            images[code] = load_image(Path(deck["_dir"]) / slides[code]["image"])
        return images[code]

    truth: dict[str, Any] = {"photos": [], "videos": []}
    n_photo = 0
    for b in deck["blocks"]:
        nominal = b["nominal"] or {}
        if b["mode"] == "still":
            base = _base_params(nominal, photo_size, rng)
            tripod = nominal.get("support", "tripod") == "tripod"
            bg = _background(photo_size, np.random.default_rng([seed, b["index"], 7]))
            p = base
            for code in b["items"]:
                s = slides[code]
                if s["kind"] == "marker":   # a twin reuses the exact pose of the marker shot before it
                    p = _jitter(base, rng, 0.05 if tripod else 1.5, 0.002 if tripod else 0.03)
                    cap = capture(slide_img(code), {}, p, rng, fit_in_frame=True, background=bg)
                else:
                    cap = capture(slide_img(code), {}, p, rng, fit_in_frame=False, background=bg)
                n_photo += 1
                name = f"IMG_{n_photo:04d}.jpg"
                when += dt.timedelta(seconds=3, milliseconds=int(rng.integers(0, 900)))
                _save_jpeg(out / "photos" / name, cap.image, p.jpeg_quality, when, _f35(photo_size))
                H = _homography(tuple(deck["display"]), cap.quad)
                truth["photos"].append({"file": name, "code": code, "kind": s["kind"], "H": H.tolist(),
                                        "params": p.to_dict()})
            continue
        truth["videos"].append(_film_block(deck, b, out, rng, seed, video_size, fps, lead_s, clock_rate, tear,
                                           write_log, slide_img))
    if extra_shots and truth["photos"]:
        # a photo of a title card (must be ignored) and an unrelated photo (must be rejected)
        title = deck["blocks"][0]["title_code"]
        p = _base_params({"distance": "mid"}, photo_size, rng)
        cap = capture(slide_img(title), {}, p, rng)
        for name, img in (("IMG_9001.jpg", cap.image), ("IMG_9002.jpg", _background(photo_size, rng))):
            when += dt.timedelta(seconds=5)
            _save_jpeg(out / "photos" / name, img, 90, when, _f35(photo_size))
        truth["extra"] = {"IMG_9001.jpg": "title_card", "IMG_9002.jpg": "no_screen"}
    if screenshots:
        # a full-screen screenshot of the slideshow at 1:1 is exactly the slide image (clean baseline)
        (out / "screenshots").mkdir(exist_ok=True)
        marks = [c for b in deck["blocks"] if b["mode"] == "still" for c in b["items"] if slides[c]["kind"] == "marker"]
        for k, code in enumerate(marks[:screenshots]):
            cv2.imwrite(str(out / "screenshots" / f"Screenshot_{k:02d}.png"), slide_img(code))
        truth["screenshots"] = marks[:screenshots]
    (out / "session.yaml").write_text(yaml.safe_dump({
        "session": deck["session"], "deck": str(Path(deck["_dir"])), "capture_date": date,
        "device_model": "visrec-sim camera (SIMULATED)", "monitor_model": "virtual display (SIMULATED)",
        "monitor_width_mm": 597.0, "lighting": "room_on", "operator": "simulator",
        "content_owner": "visrec project (synthetic renderer output)",
        "authorization": "SIMULATED capture of self-generated content", "license": "proprietary, project internal",
        "camera": {"focal_35mm": _f35(video_size)}, "simulated": True,
        "notes": "virtual photographer (visrec.physical.simulate); not physical evidence"}, sort_keys=False))
    (out / "_truth" / "truth.json").write_text(json.dumps(truth))
    return truth


def _film_block(deck: dict[str, Any], b: dict[str, Any], out: Path, rng: np.random.Generator, seed: int,
                size: tuple[int, int], fps: float, lead_s: float, clock_rate: float, tear: bool,
                write_log: bool, slide_img: Any) -> dict[str, Any]:
    nominal = b["nominal"] or {}
    T = float(b["interval_s"])
    n_steps = int(b["steps"])
    items = b["items"]
    dur = lead_s + n_steps * T * clock_rate + 0.6
    n_frames = int(dur * fps)
    base = _base_params(nominal, size, rng)
    bg = _background(size, np.random.default_rng([seed, b["index"], 11]))
    (out / "videos").mkdir(exist_ok=True)
    path = out / "videos" / f"{b['name']}.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    readout = 0.8 / fps
    frames_truth = []
    walk = np.zeros(3)
    amp = 0.02 if nominal.get("support") == "tripod" else 1.0
    for i in range(n_frames):
        t = i / fps
        walk = 0.9 * walk + rng.normal(0, [0.6 * amp, 0.6 * amp, 0.004 * amp])
        p = _jitter(base, rng, 0.1, 0.0)
        p.yaw += float(walk[0]); p.pitch += float(walk[1]); p.screen_frac = float(np.clip(p.screen_frac + walk[2], 0.3, 0.92))
        if nominal.get("motion") == "walk":
            p.screen_frac = float(0.6 + 0.25 * math.sin(2 * math.pi * t / max(dur, 1e-6)))
        if nominal.get("motion") == "arc":
            p.yaw = float(45 * math.sin(2 * math.pi * t / max(dur, 1e-6)))

        def code_at(tt: float) -> int:
            tau = (tt - lead_s) / clock_rate
            if tau < 0:
                return b["title_code"]
            j = int(math.floor(tau / T))
            return items[j % len(items)] if j < n_steps else b["end_code"]

        c0, c1 = code_at(t), code_at(t + readout)
        cap = capture(slide_img(c0), {}, p, rng, fit_in_frame=True, background=bg)
        img, torn = cap.image, False
        if tear and c1 != c0:
            # rolling shutter: rows read after the switch show the next slide
            tau_b = (math.floor((t + readout - lead_s) / clock_rate / T)) * T * clock_rate + lead_s
            frac = float(np.clip((tau_b - t) / readout, 0, 1))
            p2 = CaptureParams(**{**p.__dict__})
            cap2 = capture(slide_img(c1), {}, p2, rng, fit_in_frame=False, background=bg)
            row = int(round(frac * size[1]))
            img = img.copy(); img[row:] = cap2.image[row:]
            torn = 0 < row < size[1]
        vw.write(img)
        tau = (t - lead_s) / clock_rate
        step = int(math.floor(tau / T)) if 0 <= tau < n_steps * T else None
        frames_truth.append({"i": i, "t": round(t, 4), "code": c0, "step": step, "torn": torn,
                             "H": _homography(tuple(deck["display"]), cap.quad).tolist()})
    vw.release()
    if write_log:
        t0 = 100000.0
        events = [{"type": "load", "t": 0.0}, {"type": "block_start", "block": b["name"], "autoplay": False,
                                                "t0": t0, "interval_ms": T * 1000, "steps": n_steps}]
        for j in range(n_steps):
            events.append({"type": "shown", "block": b["name"], "step": j, "code": items[j % len(items)],
                           "t": t0 + j * T * 1000 + float(rng.uniform(5, 20))})
        (out / f"playback_{deck['deck_id']}_{b['name']}.json").write_text(
            json.dumps({"deck_id": deck["deck_id"], "events": events}))
    return {"file": path.name, "block": b["name"], "fps": fps, "lead_s": lead_s, "clock_rate": clock_rate,
            "frames": frames_truth}
