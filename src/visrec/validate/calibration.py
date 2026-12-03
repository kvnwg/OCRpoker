"""Confidence calibration: maps engine-native scores to P(correct).

Calibrators are fitted on the *train* (or validation) split only and evaluated
on held-out splits. They are saved as versioned checkpoints.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


class Calibrator:
    kind = "identity"

    def transform(self, conf: float) -> float:
        return conf

    def transform_many(self, confs: np.ndarray) -> np.ndarray:
        return np.array([self.transform(float(c)) for c in confs])

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind}

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @staticmethod
    def load(path: str | Path) -> "Calibrator":
        d = json.loads(Path(path).read_text())
        return {"platt": PlattCalibrator, "histogram": HistogramCalibrator,
                "identity": lambda **_: Calibrator()}[d["kind"]](**{k: v for k, v in d.items()
                                                                    if k not in ("kind", "meta")})


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


@dataclass
class PlattCalibrator(Calibrator):
    a: float = 1.0
    b: float = 0.0
    kind = "platt"

    @classmethod
    def fit(cls, confs: np.ndarray, correct: np.ndarray, l2: float = 1e-3, iters: int = 100) -> "PlattCalibrator":
        x = _logit(np.asarray(confs, float))
        y = np.asarray(correct, float)
        w = np.array([1.0, 0.0])
        X = np.stack([x, np.ones_like(x)], axis=1)

        def loss(v: np.ndarray) -> float:  # L2-regularised log-loss, overflow-free
            z = X @ v
            return float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * l2 * (v @ v))

        f = loss(w)
        for _ in range(iters):  # Newton-Raphson with a backtracking (Armijo) line search
            p = np.exp(-np.logaddexp(0.0, -(X @ w)))
            g = X.T @ (p - y) + l2 * w
            H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(2)
            step = np.linalg.solve(H, g)
            # A full Newton step can overshoot and diverge (seen on PP-OCRv5 scores in Phase 2:
            # a = 2.2e6); halve it until the loss decreases sufficiently.
            t = 1.0
            while t > 1e-12 and loss(w - t * step) > f - 1e-4 * t * float(g @ step):
                t *= 0.5
            if t <= 1e-12:
                break
            w = w - t * step
            f = loss(w)
            if np.abs(t * step).max() < 1e-8:
                break
        return cls(float(w[0]), float(w[1]))

    def transform(self, conf: float) -> float:
        return float(1 / (1 + np.exp(-(self.a * _logit(np.array([conf]))[0] + self.b))))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "a": self.a, "b": self.b}


@dataclass
class HistogramCalibrator(Calibrator):
    edges: list[float]
    values: list[float]
    kind = "histogram"

    @classmethod
    def fit(cls, confs: np.ndarray, correct: np.ndarray, n_bins: int = 10, prior: float = 2.0) -> "HistogramCalibrator":
        confs = np.asarray(confs, float); correct = np.asarray(correct, float)
        edges = np.unique(np.quantile(confs, np.linspace(0, 1, n_bins + 1)))
        edges[0], edges[-1] = 0.0, 1.0 + 1e-9
        base = correct.mean() if len(correct) else 0.5
        vals = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (confs >= lo) & (confs < hi)
            # Beta prior shrinks sparse bins toward the global rate
            vals.append(float((correct[m].sum() + prior * base) / (m.sum() + prior)))
        return cls(edges.tolist(), vals)

    def transform(self, conf: float) -> float:
        i = int(np.searchsorted(self.edges, conf, side="right") - 1)
        return self.values[min(max(i, 0), len(self.values) - 1)]

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "edges": self.edges, "values": self.values}
