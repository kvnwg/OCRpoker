from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..types import Candidate


class EngineUnavailable(RuntimeError):
    pass


class OCREngine(ABC):
    """Recognise a single text line in a crop, optionally constrained by a charset.

    ``confidence`` is engine-native mapped to [0, 1]. It is NOT assumed to be
    calibrated; calibration is a separate, measured component.
    """
    name: str = "base"

    @abstractmethod
    def recognize_line(self, crop: np.ndarray, charset: str = "") -> list[Candidate]:
        """Return candidates (best first). Empty list means nothing was read."""

    def detect_text(self, img: np.ndarray) -> list[np.ndarray]:
        """Optional: return text-line boxes as (4,2) quads in ``img`` coordinates."""
        raise NotImplementedError(f"{self.name} has no text detector")

    @property
    def supports_detection(self) -> bool:
        return False

    @abstractmethod
    def version(self) -> str: ...
