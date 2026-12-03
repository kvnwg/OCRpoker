"""Versioned checkpoints for learned components (calibrators now; models later).

A checkpoint is a directory with ``artifact.*`` plus ``checkpoint.json`` holding
the SHA-256 of the artifact, creation time, the run that produced it and the
data it was fitted on, so any reported result can be traced to its inputs.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from .data.manifest import file_sha256


def save_checkpoint(src_file: str | Path, dest_dir: str | Path, meta: dict[str, Any]) -> Path:
    dest = Path(dest_dir)
    if dest.exists():
        raise FileExistsError(f"checkpoint {dest} exists; checkpoints are immutable")
    dest.mkdir(parents=True)
    art = dest / ("artifact" + Path(src_file).suffix)
    shutil.copy2(src_file, art)
    info = {"artifact": art.name, "sha256": file_sha256(art), "created": time.strftime("%Y-%m-%dT%H:%M:%S"), **meta}
    (dest / "checkpoint.json").write_text(json.dumps(info, indent=1))
    return art


def verify_checkpoint(dest_dir: str | Path) -> Path:
    dest = Path(dest_dir)
    info = json.loads((dest / "checkpoint.json").read_text())
    art = dest / info["artifact"]
    if file_sha256(art) != info["sha256"]:
        raise ValueError(f"checkpoint {dest}: artifact hash mismatch")
    return art
