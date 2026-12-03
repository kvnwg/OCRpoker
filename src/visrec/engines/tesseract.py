"""Tesseract 5 (LSTM) adapter via its TSV output."""
from __future__ import annotations

import shutil
import sys

import cv2
import numpy as np

from ..types import Candidate
from .base import EngineUnavailable, OCREngine


class TesseractEngine(OCREngine):
    name = "tesseract"

    def __init__(self, psm: int = 7, oem: int = 1, lang: str = "eng", use_charset: bool = True,
                 extra_config: str = ""):
        try:
            import pytesseract
        except ImportError as e:
            raise EngineUnavailable("pip install pytesseract") from e
        if shutil.which("tesseract") is None:
            raise EngineUnavailable("tesseract binary not on PATH (macOS: brew install tesseract)")
        self._pt = pytesseract
        self.psm, self.oem, self.lang = psm, oem, lang
        self.use_charset = use_charset
        self.extra_config = extra_config
        self.n_engine_errors = 0  # crops on which the tesseract binary failed (see recognize_line)

    def version(self) -> str:
        return f"tesseract-{self._pt.get_tesseract_version()}"

    def _config(self, charset: str, psm: int | None = None) -> str:
        cfg = f"--oem {self.oem} --psm {psm or self.psm} {self.extra_config}"
        if self.use_charset and charset:
            # tesseract's whitelist cannot contain spaces in the CLI form
            safe = "".join(ch for ch in dict.fromkeys(charset) if not ch.isspace())
            cfg += f" -c tessedit_char_whitelist={safe}"
        return cfg

    def recognize_line(self, crop: np.ndarray, charset: str = "") -> list[Candidate]:
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if crop.ndim == 3 else crop
        try:
            data = self._pt.image_to_data(rgb, lang=self.lang, config=self._config(charset),
                                          output_type=self._pt.Output.DICT)
        except self._pt.TesseractError as e:
            # The tesseract binary can abort on rare crops (observed: SIGFPE, return code -8, in
            # Phase 2). One crop must not abort a whole run: report "nothing recognised", so the
            # field is NOT_DETECTED (never accepted), and count it.
            self.n_engine_errors += 1
            print(f"[tesseract] engine error {e.status} on crop {crop.shape}: field not detected", file=sys.stderr)
            return []
        words, confs = [], []
        for txt, conf in zip(data["text"], data["conf"]):
            conf = float(conf)
            if conf < 0 or not str(txt).strip():
                continue
            words.append(str(txt).strip())
            confs.append(conf / 100.0)
        if not words:
            return []
        # line confidence = weakest word (a line is only as reliable as its worst token)
        return [Candidate(" ".join(words), float(min(confs)))]

    @property
    def supports_detection(self) -> bool:
        return True

    def detect_text(self, img: np.ndarray) -> list[np.ndarray]:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
        d = self._pt.image_to_data(rgb, lang=self.lang, config=f"--oem {self.oem} --psm 11",
                                   output_type=self._pt.Output.DICT)
        # aggregate words into lines (block, par, line)
        lines: dict[tuple[int, int, int], list[tuple[int, int, int, int]]] = {}
        for i, txt in enumerate(d["text"]):
            if float(d["conf"][i]) < 0 or not str(txt).strip():
                continue
            key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
            lines.setdefault(key, []).append((d["left"][i], d["top"][i], d["width"][i], d["height"][i]))
        quads = []
        for boxes in lines.values():
            x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
            x1 = max(b[0] + b[2] for b in boxes); y1 = max(b[1] + b[3] for b in boxes)
            quads.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32))
        return quads
