"""OCR engine adapters. All engines implement ``OCREngine``."""
from __future__ import annotations

from typing import Any

from .base import OCREngine, EngineUnavailable


def create_engine(name: str, **params: Any) -> OCREngine:
    if name == "tesseract":
        from .tesseract import TesseractEngine
        return TesseractEngine(**params)
    if name == "rapidocr":
        from .rapidocr import RapidOCREngine
        return RapidOCREngine(**params)
    if name == "ppocrv5":
        from .ppocrv5 import PPOCRv5Engine
        return PPOCRv5Engine(**params)
    raise ValueError(f"unknown engine {name!r}")


def available_engines() -> dict[str, str]:
    """Map engine name -> version string, for engines importable in this environment."""
    out: dict[str, str] = {}
    for name in ("tesseract", "rapidocr", "ppocrv5"):
        try:
            out[name] = create_engine(name).version()
        except EngineUnavailable:
            pass
    return out
