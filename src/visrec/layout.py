"""Interface layout specifications.

A layout is *data*, not code: it describes where fields live on a rectified
screen (normalised coordinates) and what format each field must satisfy. New
interfaces are supported by adding a layout file, never by adding
interface-specific branches to recognition code.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Built-in field kinds. ``pattern`` on the FieldSpec overrides the default.
KIND_DEFAULTS: dict[str, dict[str, str]] = {
    "integer": {"pattern": r"^-?\d{1,3}(,\d{3})*$|^-?\d+$", "charset": "0123456789,-"},
    "decimal": {"pattern": r"^-?(\d{1,3}(,\d{3})*|\d+)(\.\d+)?$", "charset": "0123456789,.-"},
    "currency": {"pattern": r"^-?[$€£]?(\d{1,3}(,\d{3})*|\d+)(\.\d{2})?$", "charset": "0123456789,.-$€£"},
    "percent": {"pattern": r"^-?\d+(\.\d+)?%$", "charset": "0123456789.-%"},
    "time": {"pattern": r"^\d{1,2}:\d{2}(:\d{2})?$", "charset": "0123456789:"},
    "text": {"pattern": r"^.+$", "charset": ""},
}

NUMERIC_KINDS = {"integer", "decimal", "currency", "percent", "time"}


@dataclass(frozen=True)
class FieldSpec:
    name: str
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 normalised to [0, 1]
    kind: str = "text"
    pattern: str | None = None
    charset: str | None = None
    required: bool = True

    def __post_init__(self) -> None:
        if self.kind not in KIND_DEFAULTS:
            raise ValueError(f"field {self.name!r}: unknown kind {self.kind!r}")
        x0, y0, x1, y1 = self.bbox
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f"field {self.name!r}: bbox {self.bbox} not a valid normalised box")

    @property
    def is_numeric(self) -> bool:
        return self.kind in NUMERIC_KINDS

    @property
    def regex(self) -> re.Pattern[str]:
        return re.compile(self.pattern or KIND_DEFAULTS[self.kind]["pattern"])

    @property
    def allowed_chars(self) -> str:
        return self.charset if self.charset is not None else KIND_DEFAULTS[self.kind]["charset"]

    def pixel_box(self, width: int, height: int, pad: float = 0.0) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = self.bbox
        pw, ph = (x1 - x0) * pad, (y1 - y0) * pad
        return (
            max(0, int(round((x0 - pw) * width))),
            max(0, int(round((y0 - ph) * height))),
            min(width, int(round((x1 + pw) * width))),
            min(height, int(round((y1 + ph) * height))),
        )


@dataclass(frozen=True)
class LayoutSpec:
    layout_id: str
    canvas_width: int
    canvas_height: int
    fields: tuple[FieldSpec, ...] = field(default_factory=tuple)

    @property
    def aspect(self) -> float:
        return self.canvas_width / self.canvas_height

    def field(self, name: str) -> FieldSpec:
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout_id": self.layout_id,
            "canvas": {"width": self.canvas_width, "height": self.canvas_height},
            "fields": [
                {k: v for k, v in {
                    "name": f.name, "bbox": [round(c, 5) for c in f.bbox], "kind": f.kind,
                    "pattern": f.pattern, "charset": f.charset, "required": f.required,
                }.items() if v is not None}
                for f in self.fields
            ],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LayoutSpec":
        names = [f["name"] for f in d["fields"]]
        if len(names) != len(set(names)):
            raise ValueError(f"layout {d.get('layout_id')}: duplicate field names")
        return cls(
            layout_id=d["layout_id"],
            canvas_width=int(d["canvas"]["width"]),
            canvas_height=int(d["canvas"]["height"]),
            fields=tuple(
                FieldSpec(
                    name=f["name"], bbox=tuple(f["bbox"]), kind=f.get("kind", "text"),
                    pattern=f.get("pattern"), charset=f.get("charset"), required=f.get("required", True),
                )
                for f in d["fields"]
            ),
        )


def load_layout(path: str | Path) -> LayoutSpec:
    with open(path) as fh:
        return LayoutSpec.from_dict(yaml.safe_load(fh))


def save_layout(layout: LayoutSpec, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump(layout.to_dict(), fh, sort_keys=False)


class LayoutRegistry:
    """Loads every ``*.yaml`` layout in a directory, keyed by ``layout_id``."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self._layouts: dict[str, LayoutSpec] = {}
        for p in sorted(self.directory.glob("*.yaml")):
            lay = load_layout(p)
            if lay.layout_id in self._layouts:
                raise ValueError(f"duplicate layout_id {lay.layout_id} in {p}")
            self._layouts[lay.layout_id] = lay

    def __getitem__(self, layout_id: str) -> LayoutSpec:
        return self._layouts[layout_id]

    def __contains__(self, layout_id: str) -> bool:
        return layout_id in self._layouts

    def ids(self) -> list[str]:
        return list(self._layouts)
