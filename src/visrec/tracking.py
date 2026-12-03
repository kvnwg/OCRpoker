"""File-based experiment tracking (no external service).

Each run gets ``runs/<timestamp>_<name>/`` containing the resolved config,
provenance (git commit, dataset + split hashes, engine version, environment),
metrics and per-field predictions. ``runs/index.jsonl`` is an append-only ledger.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml


def git_state(repo: Path | None = None) -> dict[str, Any]:
    cwd = str(repo or Path.cwd())
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "configs"], cwd=cwd,
                                    capture_output=True, text=True).stdout.strip())
        return {"commit": commit or None, "dirty": dirty}
    except FileNotFoundError:
        return {"commit": None, "dirty": None}


class Run:
    def __init__(self, root: str | Path, name: str):
        self.root = Path(root)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.dir = self.root / f"{stamp}_{name}"
        i = 1
        while self.dir.exists():
            self.dir = self.root / f"{stamp}_{name}_{i}"; i += 1
        self.dir.mkdir(parents=True)
        self.name = name
        self.meta: dict[str, Any] = {"name": name, "started": stamp, "argv": sys.argv, "git": git_state()}

    def log_config(self, cfg: dict[str, Any]) -> None:
        (self.dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    def log_json(self, name: str, obj: Any) -> Path:
        p = self.dir / name
        p.write_text(json.dumps(obj, indent=1, default=str))
        return p

    def log_rows(self, name: str, rows: list[dict[str, Any]]) -> None:
        with open(self.dir / name, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, default=str) + "\n")

    def finish(self, metrics_summary: dict[str, Any]) -> None:
        self.meta["finished"] = time.strftime("%Y%m%d-%H%M%S")
        self.log_json("meta.json", self.meta)
        with open(self.root / "index.jsonl", "a") as fh:
            fh.write(json.dumps({"run": self.dir.name, **{k: self.meta.get(k) for k in ("name", "git")},
                                 "summary": metrics_summary}, default=str) + "\n")
