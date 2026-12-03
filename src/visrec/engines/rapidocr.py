"""PP-OCRv3 detector + recogniser (ONNX) via the rapidocr-onnxruntime package.

The package's high-level ``RapidOCR`` wrapper is bypassed: we call the detector
and recogniser directly so that recognition can run on pre-cropped fields and
so that the charset constraint is applied explicitly and visibly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..types import Candidate
from .base import EngineUnavailable, OCREngine


class RapidOCREngine(OCREngine):
    name = "rapidocr"

    def __init__(self, enforce_charset: bool = False, det_limit_side_len: int = 736,
                 intra_op_threads: int | None = None):
        try:
            import rapidocr_onnxruntime as r
            from rapidocr_onnxruntime.ch_ppocr_v3_det import TextDetector
            from rapidocr_onnxruntime.ch_ppocr_v3_rec import TextRecognizer
            from rapidocr_onnxruntime.utils import read_yaml
        except ImportError as e:
            raise EngineUnavailable("pip install 'rapidocr-onnxruntime>=1.2,<1.3'") from e
        root = Path(r.__file__).parent
        cfg = read_yaml(str(root / "config.yaml"))
        for k in ("Det", "Rec"):
            cfg[k]["model_path"] = str(root / cfg[k]["model_path"])
        cfg["Det"]["limit_side_len"] = det_limit_side_len
        self._rec = TextRecognizer(cfg["Rec"])
        self._det_cfg = cfg["Det"]
        self._det = None
        self._TextDetector = TextDetector
        self.enforce_charset = enforce_charset
        try:
            import importlib.metadata as md
            self._ver = md.version("rapidocr-onnxruntime")
        except Exception:
            self._ver = "unknown"

    def version(self) -> str:
        return f"rapidocr-onnxruntime-{self._ver}/PP-OCRv3"

    def recognize_line(self, crop: np.ndarray, charset: str = "") -> list[Candidate]:
        img = crop if crop.ndim == 3 else np.repeat(crop[:, :, None], 3, axis=2)
        res, _ = self._rec([img])
        if not res:
            return []
        text, score = res[0]
        text = str(text).strip()
        if self.enforce_charset and charset:
            # Explicit, recorded filtering (not silent correction): dropped chars lower confidence.
            kept = "".join(ch for ch in text if ch in charset or ch == " ")
            if kept != text:
                score = float(score) * (len(kept) / max(len(text), 1))
                text = kept
        if not text:
            return []
        return [Candidate(text, float(score))]

    @property
    def supports_detection(self) -> bool:
        return True

    def detect_text(self, img: np.ndarray) -> list[np.ndarray]:
        if self._det is None:
            self._det = self._TextDetector(self._det_cfg)
        img3 = img if img.ndim == 3 else np.repeat(img[:, :, None], 3, axis=2)
        boxes, _ = self._det(img3)
        if boxes is None:
            return []
        return [np.asarray(b, np.float32).reshape(4, 2) for b in boxes]
