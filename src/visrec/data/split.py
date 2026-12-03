"""Reproducible, leakage-free dataset splitting.

* ``test_ood``  : entire interface families, never seen in train/val.
* ``train`` / ``val`` / ``test_id`` : remaining data, split by *recording session*
  (all frames of a session land in the same split).
* ``session_overrides`` (optional): explicit session -> split assignments that take precedence
  over the hash (but never over ``test_ood``); used for the sealed physical hold-out session.

Assignment is a pure function of (group key, seed) via SHA-256, so it is
stable when samples are added: existing groups never move between splits.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .manifest import Dataset, Sample, file_sha256


def _u(key: str, seed: int) -> float:
    h = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


@dataclass
class SplitConfig:
    seed: int = 1234
    ood_families: list[str] = field(default_factory=list)  # explicit; else chosen by hash
    ood_family_fraction: float = 0.25
    val_fraction: float = 0.15
    test_id_fraction: float = 0.2
    # real camera data and synthetic data can be restricted per split
    eval_sources: list[str] | None = None  # e.g. ["camera"] once real data exists
    # explicit {session_id: split}; applied after test_ood, before the hash (sealed hold-out sessions)
    session_overrides: dict[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def assign_splits(samples: list[Sample], cfg: SplitConfig) -> dict[str, list[str]]:
    families = sorted({s.interface_family for s in samples})
    if cfg.ood_families:
        ood = set(cfg.ood_families)
    else:
        n = max(1, round(len(families) * cfg.ood_family_fraction)) if len(families) > 1 else 0
        ood = set(sorted(families, key=lambda f: _u("family:" + f, cfg.seed))[:n])

    overrides = cfg.session_overrides or {}
    bad = sorted({v for v in overrides.values()} - {"train", "val", "test_id"})
    if bad:
        raise ValueError(f"session_overrides may only assign train/val/test_id, got {bad}")
    splits: dict[str, list[str]] = defaultdict(list)
    for s in samples:
        if s.interface_family in ood:
            name = "test_ood"
        elif s.session_id in overrides:
            name = overrides[s.session_id]
        else:
            u = _u("session:" + s.session_id, cfg.seed)
            if u < cfg.test_id_fraction:
                name = "test_id"
            elif u < cfg.test_id_fraction + cfg.val_fraction:
                name = "val"
            else:
                name = "train"
        if cfg.eval_sources and name != "train" and s.source not in cfg.eval_sources:
            name = "train"  # off-source samples are only ever used for training
            if s.interface_family in ood:
                continue  # never let an OOD family leak into training
        splits[name].append(s.sample_id)
    for k in ("train", "val", "test_id", "test_ood"):
        splits.setdefault(k, [])
    return {k: sorted(v) for k, v in splits.items()}


def check_leakage(samples: list[Sample], splits: dict[str, list[str]]) -> list[str]:
    """Return a list of leakage violations (empty == clean).

    Checks: a sample in two splits; a recording session in two splits; an OOD
    family appearing outside ``test_ood``.
    """
    by_id = {s.sample_id: s for s in samples}
    problems: list[str] = []
    sample_split: dict[str, str] = {}
    session_split: dict[str, str] = {}
    for split, ids in splits.items():
        for i in ids:
            if i in sample_split:
                problems.append(f"sample {i} in both {sample_split[i]} and {split}")
            sample_split[i] = split
            sess = by_id[i].session_id
            prev = session_split.setdefault(sess, split)
            if prev != split:
                problems.append(f"session {sess} in both {prev} and {split}")
    ood_fams = {by_id[i].interface_family for i in splits.get("test_ood", [])}
    for split in ("train", "val", "test_id"):
        bad = ood_fams & {by_id[i].interface_family for i in splits.get(split, [])}
        if bad:
            problems.append(f"OOD families {sorted(bad)} also present in {split}")
    return sorted(set(problems))


def write_splits(ds: Dataset, cfg: SplitConfig) -> dict[str, Any]:
    splits = assign_splits(ds.samples, cfg)
    problems = check_leakage(ds.samples, splits)
    if problems:
        raise RuntimeError("split leakage detected:\n" + "\n".join(problems))
    by_id = {s.sample_id: s for s in ds.samples}
    summary = {k: {"samples": len(v),
                   "sessions": len({by_id[i].session_id for i in v}),
                   "families": sorted({by_id[i].interface_family for i in v})}
               for k, v in splits.items()}
    out = {"manifest_sha256": file_sha256(ds.root / "manifest.jsonl"), "config": cfg.to_dict(),
           "summary": summary, "splits": splits}
    (ds.root / "splits.json").write_text(json.dumps(out, indent=1))
    return out
