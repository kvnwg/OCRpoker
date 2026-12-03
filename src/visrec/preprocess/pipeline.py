"""Declarative preprocessing pipelines built from the op registry."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .ops import OPS


@dataclass(frozen=True)
class OpSpec:
    op: str
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, d: str | dict[str, Any]) -> "OpSpec":
        if isinstance(d, str):
            return cls(d)
        d = dict(d)
        name = d.pop("op")
        return cls(name, d)

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.op, **self.params}


class OpPipeline:
    def __init__(self, specs: list[OpSpec]):
        unknown = [s.op for s in specs if s.op not in OPS]
        if unknown:
            raise ValueError(f"unknown preprocessing ops: {unknown}; known: {sorted(OPS)}")
        self.specs = list(specs)

    @classmethod
    def from_config(cls, items: list[Any] | None) -> "OpPipeline":
        return cls([OpSpec.parse(i) for i in (items or [])])

    def __call__(self, img: np.ndarray) -> np.ndarray:
        for s in self.specs:
            img = OPS[s.op](img, **s.params)
        return img

    def __len__(self) -> int:
        return len(self.specs)

    def to_config(self) -> list[dict[str, Any]]:
        return [s.to_dict() for s in self.specs]
