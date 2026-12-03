"""Structured output. JSON Lines, one record per image/frame."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .types import RecordResult


def write_records(records: Iterable[RecordResult], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as fh:
        for r in records:
            fh.write(json.dumps(r.to_dict()) + "\n")
            n += 1
    return n
