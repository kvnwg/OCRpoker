"""Turn engine candidates into a gated FieldResult."""
from __future__ import annotations

from ..layout import FieldSpec
from ..types import Candidate, FieldResult, FieldStatus
from .calibration import Calibrator
from .normalize import normalize


def validate_field(spec: FieldSpec, candidates: list[Candidate], min_confidence: float,
                   calibrator: Calibrator | None = None) -> FieldResult:
    if not candidates:
        return FieldResult(spec.name, FieldStatus.NOT_DETECTED, None, None, None, None)

    best = candidates[0]
    raw_conf = float(best.confidence)
    conf = calibrator.transform(raw_conf) if calibrator is not None else raw_conf
    norm = normalize(best.text, spec.kind)

    if not norm:
        return FieldResult(spec.name, FieldStatus.NOT_DETECTED, None, best.text, conf, raw_conf)
    if not spec.regex.match(norm):
        return FieldResult(spec.name, FieldStatus.INVALID_FORMAT, None, best.text, conf, raw_conf,
                           notes=["format mismatch"])
    if conf < min_confidence:
        return FieldResult(spec.name, FieldStatus.LOW_CONFIDENCE, None, best.text, conf, raw_conf,
                           notes=[f"confidence {conf:.3f} < {min_confidence:.3f}"])
    return FieldResult(spec.name, FieldStatus.ACCEPTED, norm, best.text, conf, raw_conf)
