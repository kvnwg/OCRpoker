"""Image-quality assessment (IQA).

Cheap, interpretable measurements used (a) to stratify benchmark results by
capture condition and (b) as candidate signals for rejecting unreadable inputs.
None of these scores is used to gate output until an experiment shows it helps.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class QualityReport:
    sharpness: float          # variance of Laplacian (higher = sharper)
    mean_luma: float          # 0-255
    clipped_high: float       # fraction of near-saturated pixels (glare / overexposure)
    clipped_low: float        # fraction of near-black pixels (underexposure)
    contrast: float           # p95 - p5 luma
    color_cast: float         # max deviation of channel means from their average (WB error proxy)
    highfreq_energy: float    # fraction of spectral energy in the top band (moiré / noise proxy)

    def to_dict(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in asdict(self).items()}


def assess(img: np.ndarray) -> QualityReport:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    p5, p95 = np.percentile(gray, [5, 95])
    if img.ndim == 3:
        means = img.reshape(-1, 3).mean(axis=0)
        cast = float(np.abs(means - means.mean()).max())
    else:
        cast = 0.0
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    spec = np.abs(np.fft.fftshift(np.fft.fft2(small - small.mean()))) ** 2
    yy, xx = np.mgrid[-128:128, -128:128]
    r = np.sqrt(xx ** 2 + yy ** 2)
    hf = float(spec[r > 90].sum() / max(spec.sum(), 1e-9))
    return QualityReport(lap, float(gray.mean()), float((gray >= 250).mean()), float((gray <= 5).mean()),
                         float(p95 - p5), cast, hf)
