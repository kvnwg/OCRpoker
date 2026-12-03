"""Recognition pipeline: ingestion -> geometry -> preprocessing -> recognition -> validation.

Every stage is configured declaratively (see ``configs/pipelines``) and timed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .engines import OCREngine, create_engine
from .geometry.lens import CameraIntrinsics, undistort
from .geometry.screen import ContourScreenDetector, FixedQuadDetector, rectify
from .layout import LayoutSpec
from .preprocess.pipeline import OpPipeline
from .types import FieldResult, FieldStatus, RecordResult, ScreenLocalization
from .validate.calibration import Calibrator
from .validate.validators import validate_field


@dataclass
class PipelineConfig:
    name: str = "unnamed"
    screen_mode: str = "detect"  # detect | oracle | rectified
    detector: dict[str, Any] = field(default_factory=dict)
    lens_intrinsics: str | None = None
    frame_ops: list[Any] = field(default_factory=list)
    screen_ops: list[Any] = field(default_factory=list)
    field_ops: list[Any] = field(default_factory=list)
    field_crop_pad: float = 0.0
    engine: dict[str, Any] = field(default_factory=lambda: {"name": "tesseract"})
    min_confidence: float = 0.5
    calibrator: str | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PipelineConfig":
        d = copy.deepcopy(d)
        known = set(cls.__dataclass_fields__)
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown pipeline config keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def load(cls, path: str | Path) -> "PipelineConfig":
        with open(path) as fh:
            return cls.from_dict(yaml.safe_load(fh))

    def to_dict(self) -> dict[str, Any]:
        return {k: copy.deepcopy(getattr(self, k)) for k in self.__dataclass_fields__}

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]

    def with_overrides(self, **kw: Any) -> "PipelineConfig":
        d = self.to_dict(); d.update(kw)
        return PipelineConfig.from_dict(d)


class RecognitionPipeline:
    def __init__(self, cfg: PipelineConfig, engine: OCREngine | None = None):
        self.cfg = cfg
        eng_cfg = dict(cfg.engine)
        self.engine = engine or create_engine(eng_cfg.pop("name"), **eng_cfg.get("params", {}))
        self.frame_ops = OpPipeline.from_config(cfg.frame_ops)
        self.screen_ops = OpPipeline.from_config(cfg.screen_ops)
        self.field_ops = OpPipeline.from_config(cfg.field_ops)
        self.intrinsics = CameraIntrinsics.load(cfg.lens_intrinsics) if cfg.lens_intrinsics else None
        self.calibrator = Calibrator.load(cfg.calibrator) if cfg.calibrator else None
        if cfg.screen_mode not in {"detect", "oracle", "rectified"}:
            raise ValueError(f"bad screen_mode {cfg.screen_mode}")

    def locate_screen(self, img: np.ndarray, layout: LayoutSpec,
                      known_quad: np.ndarray | None) -> ScreenLocalization:
        mode = self.cfg.screen_mode
        if mode == "rectified":
            h, w = img.shape[:2]
            return ScreenLocalization(np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32),
                                      1.0, "rectified")
        if mode == "oracle":
            if known_quad is None:
                return ScreenLocalization(None, 0.0, "oracle-missing")
            return FixedQuadDetector(known_quad).detect(img)
        params = {"expected_aspect": layout.aspect, **self.cfg.detector}
        return ContourScreenDetector(**params).detect(img)

    def process(self, img: np.ndarray, layout: LayoutSpec, source_id: str = "",
                known_quad: np.ndarray | None = None) -> RecordResult:
        t: dict[str, float] = {}
        t0 = time.perf_counter()

        if self.intrinsics is not None:
            img = undistort(img, self.intrinsics)
            # NOTE: known_quad must then be expressed in undistorted coordinates
        if len(self.frame_ops):
            img = self.frame_ops(img)
        t["frame_prep"] = _ms(t0)

        t1 = time.perf_counter()
        loc = self.locate_screen(img, layout, known_quad)
        t["screen"] = _ms(t1)
        if loc.quad is None:
            fields = {f.name: FieldResult(f.name, FieldStatus.NO_SCREEN, None, None, None, None,
                                          notes=["screen not localised"]) for f in layout.fields}
            t["total"] = _ms(t0)
            return RecordResult(source_id, layout.layout_id, fields, loc, t)

        t2 = time.perf_counter()
        screen = rectify(img, loc.quad, layout.canvas_width, layout.canvas_height)
        if len(self.screen_ops):
            screen = self.screen_ops(screen)
        t["rectify"] = _ms(t2)

        fields = {}
        t3 = time.perf_counter()
        for spec in layout.fields:
            ts = time.perf_counter()
            x0, y0, x1, y1 = spec.pixel_box(layout.canvas_width, layout.canvas_height, self.cfg.field_crop_pad)
            crop = screen[y0:y1, x0:x1]
            if crop.size == 0:
                fr = FieldResult(spec.name, FieldStatus.NOT_DETECTED, None, None, None, None, notes=["empty crop"])
            else:
                crop = self.field_ops(crop) if len(self.field_ops) else crop
                cands = self.engine.recognize_line(crop, spec.allowed_chars)
                fr = validate_field(spec, cands, self.cfg.min_confidence, self.calibrator)
            fr.latency_ms = _ms(ts)
            fields[spec.name] = fr
        t["recognize"] = _ms(t3)
        t["total"] = _ms(t0)
        return RecordResult(source_id, layout.layout_id, fields, loc, t)


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0
