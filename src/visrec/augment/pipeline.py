"""Configurable, seeded augmentation pipeline for training-time use.

Reuses the camera-simulation primitives so that augmentations and the synthetic
benchmark share one implementation. Each entry: ``{op, p, <param>: [lo, hi]}``;
range params are sampled uniformly per call. Example (configs/augment/crop_default.yaml)::

    - {op: perspective, p: 0.5, max_shift: [0.0, 0.06]}
    - {op: motion_blur, p: 0.3, length: [1, 6], angle: [0, 180]}
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import yaml

from ..data.synth import camera as C

AugFn = Callable[[np.ndarray, np.random.Generator, dict[str, float]], np.ndarray]


def _perspective(img: np.ndarray, rng: np.random.Generator, p: dict[str, float]) -> np.ndarray:
    h, w = img.shape[:2]
    s = p.get("max_shift", 0.05)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + rng.uniform(-s, s, (4, 2)).astype(np.float32) * np.float32([w, h])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)


def _downscale(img: np.ndarray, rng: np.random.Generator, p: dict[str, float]) -> np.ndarray:
    f = p.get("factor", 2.0)
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, int(w / f)), max(1, int(h / f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


AUGS: dict[str, AugFn] = {
    "perspective": _perspective,
    "motion_blur": lambda im, r, p: C.motion_blur(im, p.get("length", 3), p.get("angle", 0)),
    "defocus": lambda im, r, p: C.defocus(im, p.get("radius", 1)),
    "exposure": lambda im, r, p: C.exposure_wb(im, p.get("gain", 1), p.get("gamma", 1)),
    "white_balance": lambda im, r, p: C.exposure_wb(im, 1, 1, (p.get("b", 1), p.get("g", 1), p.get("r", 1))),
    "noise": lambda im, r, p: C.sensor_noise(im, r, p.get("sigma", 3), p.get("shot", 0.0)),
    "jpeg": lambda im, r, p: C.jpeg(im, int(p.get("quality", 75))),
    "glare": lambda im, r, p: C.add_glare(im, (p.get("u", 0.5) * im.shape[1], p.get("v", 0.5) * im.shape[0]),
                                          p.get("sigma", 0.3) * max(im.shape[:2]), p.get("intensity", 0.4)),
    "downscale": _downscale,
}


@dataclass
class AugStep:
    op: str
    p: float
    params: dict[str, Any]


class AugmentationPipeline:
    def __init__(self, steps: list[AugStep]):
        bad = [s.op for s in steps if s.op not in AUGS]
        if bad:
            raise ValueError(f"unknown augmentations {bad}; known {sorted(AUGS)}")
        self.steps = steps

    @classmethod
    def from_config(cls, items: list[dict[str, Any]]) -> "AugmentationPipeline":
        steps = []
        for it in items:
            it = dict(it)
            steps.append(AugStep(it.pop("op"), float(it.pop("p", 1.0)), it))
        return cls(steps)

    @classmethod
    def load(cls, path: str | Path) -> "AugmentationPipeline":
        return cls.from_config(yaml.safe_load(Path(path).read_text()))

    def __call__(self, img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Returns the augmented image and the list of applied ops with sampled params (for provenance)."""
        applied = []
        for s in self.steps:
            if rng.random() >= s.p:
                continue
            params = {k: (float(rng.uniform(v[0], v[1])) if isinstance(v, (list, tuple)) else v)
                      for k, v in s.params.items()}
            img = AUGS[s.op](img, rng, params)
            applied.append({"op": s.op, **params})
        return img, applied
