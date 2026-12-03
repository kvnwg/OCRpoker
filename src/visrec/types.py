"""Core data types shared by every stage of the pipeline.

Design rule: a recognition result *never* carries a value it is not prepared to
stand behind. ``FieldResult.value`` is populated only when ``status`` is
``ACCEPTED``. Raw engine output is always retained in ``raw_text`` for
diagnostics, but downstream consumers must read ``value``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import numpy as np

Quad = np.ndarray  # shape (4, 2) float32, order: TL, TR, BR, BL


class FieldStatus(str, Enum):
    ACCEPTED = "accepted"              # passed format + confidence gates
    LOW_CONFIDENCE = "low_confidence"  # text read but confidence below threshold
    INVALID_FORMAT = "invalid_format"  # text read but fails the field's format spec
    NOT_DETECTED = "not_detected"      # engine produced no text at all
    NO_SCREEN = "no_screen"            # upstream screen localisation failed


@dataclass
class Candidate:
    """One hypothesis returned by an OCR engine for a crop."""
    text: str
    confidence: float  # engine-native score mapped to [0, 1]; NOT necessarily calibrated


@dataclass
class FieldResult:
    name: str
    status: FieldStatus
    value: str | None              # normalised value, only when ACCEPTED
    raw_text: str | None           # best raw engine hypothesis (diagnostic only)
    confidence: float | None       # calibrated if a calibrator is configured, else raw
    raw_confidence: float | None
    latency_ms: float = 0.0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d


@dataclass
class ScreenLocalization:
    quad: Quad | None
    score: float
    method: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "quad": None if self.quad is None else np.asarray(self.quad).round(2).tolist(),
            "score": float(self.score),
            "method": self.method,
        }


@dataclass
class RecordResult:
    """All fields extracted from one image / frame."""
    source_id: str
    layout_id: str
    fields: dict[str, FieldResult]
    screen: ScreenLocalization | None
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return all(f.status == FieldStatus.ACCEPTED for f in self.fields.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "layout_id": self.layout_id,
            "complete": self.complete,
            "screen": None if self.screen is None else self.screen.to_dict(),
            "fields": {k: v.to_dict() for k, v in self.fields.items()},
            "timings_ms": {k: round(v, 3) for k, v in self.timings_ms.items()},
        }
